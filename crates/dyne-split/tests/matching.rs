//! The matcher (issue #561): the split depends on both the model's structure and the device map.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::matching::*;

fn unit(field: usize) -> DemandUnit {
    DemandUnit { field, compute: 10, memory: 16, rate_hz: ratio(1000, 1), pin: None, group: None, sensor: None, zone: None, pos: None }
}

fn field(name: &str) -> DemandField {
    DemandField { id: 0, name: name.to_string(), reach: Reach::Finite { hops: 1 }, iterative: false, conserved: Some("heat".to_string()), flux_form: false }
}

fn edge(src: usize, dst: usize, kind: Kind, strength: (u128, u128)) -> DemandEdge {
    DemandEdge { src, dst, kind, bytes: 4, strength: ratio(strength.0, strength.1), base: None, factor: None, raw: false, timescale_s: dyne_split::coupling::Timescale::Inf, span: 1 }
}

/// An `nx` by `ny` grid, unit `j * nx + i`; `sx`, `sy` are the strengths of the edges along x and y (`None`: no
/// edges that way); `upwind`: only the edges from lower to higher x and y.
fn grid(nx: usize, ny: usize, sx: Option<(u128, u128)>, sy: Option<(u128, u128)>, upwind: bool) -> Demand {
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: vec![unit(0); nx * ny], edges: Default::default(), fields: vec![field("u")] };
    for j in 0..ny {
        for i in 0..nx {
            let k = j * nx + i;
            if let Some(s) = sx {
                if i + 1 < nx {
                    d.edges.push(edge(k, k + 1, Kind::Flux, s));
                    if !upwind {
                        d.edges.push(edge(k + 1, k, Kind::Flux, s));
                    }
                }
            }
            if let Some(s) = sy {
                if j + 1 < ny {
                    d.edges.push(edge(k, k + nx, Kind::Flux, s));
                    if !upwind {
                        d.edges.push(edge(k + nx, k, Kind::Flux, s));
                    }
                }
            }
        }
    }
    d.edges.sort();
    d
}

fn wired(n: usize) -> Supply {
    Supply::uniform(n, 20_000_000, 1 << 20, 100_000_000, 1_000_000)
}

fn sizes(m: &Matching) -> Vec<usize> {
    m.parts.iter().map(|p| p.units.iter().map(|r| r.1 - r.0 + 1).sum()).collect()
}

#[test]
fn a_chain_on_two_equal_devices_is_halved_with_one_shared_flux() {
    let d = grid(12, 1, Some((1, 4)), None, false);
    let m = match_split(&d, &wired(2), &Settings::default()).unwrap();
    assert_eq!(sizes(&m), [6, 6]);
    assert_eq!(m.parts[0].units, [(0, 5)]);
    assert_eq!(m.interfaces.len(), 1);
    let i = &m.interfaces[0];
    assert_eq!((i.a, i.b, i.kind, i.owner, i.variables), (0, 1, Kind::Flux, Some(0), 1));
    assert_eq!((i.a_to_b.units.clone(), i.b_to_a.units.clone()), (vec![5], vec![6]));
    assert_eq!((i.a_to_b.halo_width, i.a_to_b.period_steps, i.a_to_b.bytes), (1, 1, 4));
    // 4 bytes each way at 1000 steps per second
    assert_eq!(m.networks[0].load_bps, ratio(64_000, 1));
}

#[test]
fn the_same_model_on_another_device_map_is_split_differently() {
    let d = grid(12, 1, Some((1, 4)), None, false);
    let equal = match_split(&d, &wired(2), &Settings::default()).unwrap();
    let mut s = wired(2);
    s.devices[1].flops *= 3;
    let uneven = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!(sizes(&uneven), [3, 9]);
    assert_ne!(equal.device, uneven.device);
    assert_eq!(uneven.device_dependent, Some(true));
    assert_eq!(equal.device_dependent, Some(false));
}

#[test]
fn a_grid_on_four_equal_devices_gets_blocks_not_strips() {
    let d = grid(8, 8, Some((1, 4)), Some((1, 4)), false);
    let m = match_split(&d, &wired(4), &Settings::default()).unwrap();
    assert_eq!(sizes(&m), [16, 16, 16, 16]);
    // blocks: every part exchanges 4 values each way with two neighbours (strips would exchange 8)
    assert_eq!(m.interfaces.len(), 4);
    assert!(m.interfaces.iter().all(|i| i.a_to_b.bytes == 16 && i.b_to_a.bytes == 16), "{:?}", m.label);
}

#[test]
fn equal_step_time_is_decided_by_the_weaker_edges() {
    // strong along x, weak along y: both halvings cost the same time, the cut goes through the weak edges
    let weak_y = grid(6, 6, Some((1, 4)), Some((1, 100)), false);
    let m = match_split(&weak_y, &wired(2), &Settings::default()).unwrap();
    assert_eq!(m.parts[0].units, [(0, 17)], "rows 0..3 together: the cut crosses y edges");
    let weak_x = grid(6, 6, Some((1, 100)), Some((1, 4)), false);
    let m = match_split(&weak_x, &wired(2), &Settings::default()).unwrap();
    assert_eq!(m.parts[0].units.len(), 6, "columns 0..3 together: the cut crosses x edges");
    assert!(m.alternatives.iter().any(|a| a.reason.contains("stronger")));
}

#[test]
fn edges_one_way_give_an_interface_one_way_and_no_edges_give_none() {
    // transport along x only, upwind: rows are independent, so the cut between rows exchanges nothing
    let rows = grid(6, 4, Some((1, 2)), None, true);
    let m = match_split(&rows, &wired(2), &Settings::default()).unwrap();
    assert!(m.interfaces.is_empty());
    assert_eq!(m.objective.bytes, 0);
    // one row: the cut must cross the flow, and values go downstream only
    let row = grid(12, 1, Some((1, 2)), None, true);
    let m = match_split(&row, &wired(2), &Settings::default()).unwrap();
    let i = &m.interfaces[0];
    assert_eq!((i.a_to_b.units.clone(), i.b_to_a.units.is_empty()), (vec![5], true));
}

#[test]
fn constraint_edges_and_groups_are_never_cut() {
    let mut d = grid(8, 1, Some((1, 4)), None, false);
    // units 3 and 4 are tied by a constraint, units 0 and 7 share a group
    d.edges.edit(|e| {
        if (e.src, e.dst) == (3, 4) || (e.src, e.dst) == (4, 3) {
            e.kind = Kind::Constraint;
        }
    });
    d.units[0].group = Some(7);
    d.units[7].group = Some(7);
    let m = match_split(&d, &wired(2), &Settings::default()).unwrap();
    assert_eq!(m.device[3], m.device[4]);
    assert_eq!(m.device[0], m.device[7]);
    // a group that fits no device stops with the structured error
    let mut small = wired(2);
    small.devices.iter_mut().for_each(|x| x.memory_bytes = 30);
    let e = match_split(&d, &small, &Settings::default()).unwrap_err();
    assert_eq!(e.code.as_str(), "E_CONSTRAINT_TOO_LARGE");
    assert_eq!(e.details.get("required_bytes"), Some(&dyne_split::error::Json::UInt(32)));
}

/// Two pairs of devices, each pair on its own wired network, joined by a thin wireless network through devices 1
/// and 2.
fn two_groups() -> Supply {
    let dev = |i: usize| SupplyDevice { id: format!("d{i}"), flops: 20_000_000, memory_bytes: 1 << 20, cloud: false, sensors: vec![], class: dyne_split::device_map::DeviceClass::Cpu, numeric: dyne_split::device_map::Numeric::F64, zone: None, pos: None, alive: true, parts: true };
    let net = |id: &str, wireless: bool, bps: u64| SupplyNetwork {
        id: id.to_string(),
        wireless,
        capacity_bps: bps,
        latency_ns: if wireless { 5_000_000 } else { 1_000_000 },
        energy_j_per_bit: ratio(1, 1_000_000_000),
    };
    Supply::from_networks(
        (0..4).map(dev).collect(),
        vec![net("left", false, 100_000_000), net("right", false, 100_000_000), net("thin", true, 1_000_000)],
        &[vec![0, 1], vec![2, 3], vec![1, 2]],
    )
}

#[test]
fn the_thin_network_carries_the_smallest_interface() {
    // 16 by 4: cutting across x costs 4 values, across y 16
    let d = grid(16, 4, Some((1, 4)), Some((1, 4)), false);
    let s = two_groups();
    assert_eq!(s.paths[0][3].as_ref().unwrap().devices, [0, 1, 2, 3]);
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    let thin = &m.networks[2];
    // only one interface of 4 values each way passes the thin network
    assert_eq!(thin.load_bps, ratio(4 * 4 * 2 * 8 * 1000, 1), "{} {:?}", m.label, m.interfaces);
    for i in &m.interfaces {
        assert_eq!(i.link.len(), i.networks.len() + 1);
    }
    // the same model on four devices of one wired network is split differently
    let flat = match_split(&d, &wired(4), &Settings::default()).unwrap();
    assert_eq!(m.device_dependent, Some(flat.device != m.device));
}

#[test]
fn the_same_inputs_give_the_same_result_and_auto_may_leave_devices_out() {
    let d = grid(10, 3, Some((1, 4)), Some((1, 4)), false);
    let s = two_groups();
    let a = match_split(&d, &s, &Settings::default()).unwrap();
    let b = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!(a, b);
    // a slow network: one device alone is faster than paying 5 ms of latency
    let auto = Settings { parts: Parts::Auto, ..Settings::default() };
    let m = match_split(&d, &s, &auto).unwrap();
    assert_eq!(m.parts.len(), 1);
    assert_eq!(m.unused_devices.len(), 3);
}

#[test]
fn a_field_that_reaches_everywhere_is_reported_when_split() {
    let mut d = grid(8, 1, Some((1, 4)), None, false);
    d.fields[0].reach = Reach::Global;
    d.fields[0].iterative = true;
    let m = match_split(&d, &wired(2), &Settings::default()).unwrap();
    assert_eq!(m.global_fields, [0]);
    assert!(m.interfaces[0].iterative);
}

#[test]
fn all_parts_keeps_each_device_near_its_share_and_auto_takes_the_fastest_split() {
    // compute is tiny next to the network's latency: the shortest step leaves nearly everything on one device
    let d = grid(16, 16, Some((1, 4)), Some((1, 4)), false);
    let s = wired(2);
    let all = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!(sizes(&all), [128, 128]);
    assert_eq!((all.objective.excess, all.balance_tolerance), (0, Some((1, 10))));
    let auto = match_split(&d, &s, &Settings { parts: Parts::Auto, ..Settings::default() }).unwrap();
    assert!(auto.objective.t_exact < all.objective.t_exact);
    assert_eq!(auto.balance_tolerance, None);
    // a wider margin allows a faster, less even split
    let wide = match_split(&d, &s, &Settings { balance_tolerance: (1, 2), ..Settings::default() }).unwrap();
    assert!(wide.objective.t_exact <= all.objective.t_exact);
    assert_eq!(wide.objective.excess, 0);
    // fixed units can make the margin impossible: the smallest deviation is taken and reported
    let mut pinned = d.clone();
    for u in pinned.units.iter_mut().take(200) {
        u.pin = Some("node0".into());
    }
    let m = match_split(&pinned, &s, &Settings::default()).unwrap();
    assert_eq!(sizes(&m), [200, 56]);
    assert!(m.objective.excess > 0);
}

#[test]
fn step_times_are_compared_exactly_and_slow_units_count_by_their_rate() {
    // two candidates whose step times differ by less than an attosecond are still told apart: one byte over
    // 3 bits per second against 3 bytes over 9.000000000000000001... is beyond attoseconds; here simply check that
    // equal times are equal and that the exact value orders as the shown one does
    let d = grid(12, 1, Some((1, 4)), None, false);
    let a = match_split(&d, &wired(2), &Settings::default()).unwrap();
    let b = match_split(&d, &wired(2), &Settings::default()).unwrap();
    assert_eq!(a.objective.t_exact, b.objective.t_exact);
    // units updated every fourth step count a quarter: eight slow and four fast units of the same compute weigh
    // 2 + 4, so the even split by weight is 8 slow | 4 fast
    let mut slow = grid(12, 1, Some((1, 4)), None, false);
    for u in slow.units.iter_mut().take(8) {
        u.rate_hz = ratio(250, 1);
        u.compute = 1_000_000;
    }
    for u in slow.units.iter_mut().skip(8) {
        u.compute = 500_000;
    }
    let m = match_split(&slow, &wired(2), &Settings::default()).unwrap();
    assert_eq!(sizes(&m), [8, 4]);
    assert_eq!(m.objective.excess, 0);
}

/// With fewer groups of units than devices, or with `parts = auto`, only some devices are used: the device a unit
/// is fixed to, and a device with the sensor a unit needs, are among them however slow they are (REQ-SP-6).
#[test]
fn a_slow_device_that_units_are_fixed_to_or_whose_sensor_they_need_stays_in_use() {
    // devices 0 and 1 are twice as fast as device 2
    let mut s = wired(3);
    s.devices[2].flops /= 2;
    s.devices[2].sensors = vec!["thermo".to_string()];
    for parts in [Parts::All, Parts::Auto] {
        let settings = Settings { parts, ..Settings::default() };
        // one unit, fixed to the slow device
        let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: vec![unit(0)], edges: Default::default(), fields: vec![field("u")] };
        d.units[0].pin = Some("node2".to_string());
        let m = match_split(&d, &s, &settings).unwrap();
        assert_eq!(m.device, vec![2]);
        assert_eq!(m.unused_devices, vec![0, 1]);
        // one unit that needs the sensor only the slow device has
        d.units[0].pin = None;
        d.units[0].sensor = Some("thermo".to_string());
        let m = match_split(&d, &s, &settings).unwrap();
        assert_eq!(m.device, vec![2]);
        assert_eq!(m.unused_devices, vec![0, 1]);
        // two units fixed to the slow device and a free one: the free one goes to a fast device
        let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: vec![unit(0), unit(0), unit(0)], edges: Default::default(), fields: vec![field("u")] };
        d.units[0].pin = Some("node2".to_string());
        d.units[1].pin = Some("node2".to_string());
        let m = match_split(&d, &s, &Settings { parts: Parts::All, ..Settings::default() }).unwrap();
        assert_eq!(m.device, vec![2, 2, 0]);
        assert_eq!(m.unused_devices, vec![1]);
    }
}

/// When no split is within the tolerance, the deviations from the shares are compared largest first, then the
/// second largest, and so on; the tolerance is a setting that can be given as text.
#[test]
fn outside_the_tolerance_the_deviations_are_compared_largest_first() {
    // one unit takes half of the compute: a third each is out of reach for three equal devices
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: (0..6).map(|_| unit(0)).collect(), edges: Default::default(), fields: vec![field("u")] };
    for (u, c) in d.units.iter_mut().zip([50, 12, 12, 12, 7, 7]) {
        u.compute = c;
    }
    let s = wired(3);
    let settings = Settings::default();
    // the rest as 24 + 26, or as 31 + 19: the same largest deviation, the same step time
    let even = evaluate_assignment(&d, &s, &settings, &[0, 1, 1, 2, 2, 2]).unwrap();
    let uneven = evaluate_assignment(&d, &s, &settings, &[0, 1, 1, 2, 1, 2]).unwrap();
    assert_eq!((even.excess, &even.t_exact), (uneven.excess, &uneven.t_exact));
    assert!(even.excess > 0 && even.deviations.len() == 3);
    assert!(even.deviations[1] < uneven.deviations[1] && even < uneven);
    let m = match_split(&d, &s, &settings).unwrap();
    assert_eq!(m.objective, even);
    let mut per_device = [0u64; 3];
    for (u, &dev) in d.units.iter().zip(&m.device) {
        per_device[dev] += u.compute;
    }
    per_device.sort_unstable();
    assert_eq!(per_device, [24, 26, 50]);

    let mut wide = Settings::default();
    wide.set("balance_tolerance", "0.50").unwrap();
    assert_eq!(wide.balance_tolerance, (1, 2));
    assert_eq!(match_split(&d, &s, &wide).unwrap().objective.excess, 0);
    wide.set("balance_tolerance", "1/4").unwrap();
    assert_eq!(wide.balance_tolerance, (1, 4));
    assert!(wide.set("balance_tolerance", "a lot").is_err() && wide.set("no_such", "1").is_err());
}

/// When several mandatory rules cannot be kept, the error is that of the first rule, in the fixed order of the
/// rules, which no assignment keeps together with the rules before it.
#[test]
fn of_several_broken_rules_the_first_in_their_order_is_reported() {
    use dyne_split::error::ErrorCode;
    let code = |d: &Demand, s: &Supply| match_split(d, s, &Settings::default()).err().expect("must stop").code;
    // units 0 and 1 share a device and are too large for any; units 2 and 3 share a device and are fixed to two
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: (0..4).map(|_| unit(0)).collect(), edges: Default::default(), fields: vec![field("u")] };
    d.units[0].group = Some(7);
    d.units[1].group = Some(7);
    d.units[0].memory = 1 << 30;
    d.units[2].group = Some(8);
    d.units[3].group = Some(8);
    d.units[2].pin = Some("node0".to_string());
    d.units[3].pin = Some("node1".to_string());
    assert_eq!(code(&d, &wired(2)), ErrorCode::PinnedConflict);
    // without the two pins: a sensor no device has comes before the size of the group
    d.units[3].pin = None;
    d.units[3].sensor = Some("thermo".to_string());
    assert_eq!(code(&d, &wired(2)), ErrorCode::NoSensorDevice);
    // a unit fixed to a device that lacks the sensor it needs has no device either
    let mut s = wired(2);
    s.devices[1].sensors = vec!["thermo".to_string()];
    assert_eq!(code(&d, &s), ErrorCode::NoSensorDevice);
    d.units[2].pin = None;
    assert_eq!(code(&d, &s), ErrorCode::ConstraintTooLarge);

    // two devices that no network joins, one with little memory; a chain of four units, its ends fixed to the two
    let dev = |i: usize, memory_bytes: u64| SupplyDevice { id: format!("d{i}"), flops: 20_000_000, memory_bytes, cloud: false, sensors: vec![], class: dyne_split::device_map::DeviceClass::Cpu, numeric: dyne_split::device_map::Numeric::F64, zone: None, pos: None, alive: true, parts: true };
    let mut chain = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: (0..4).map(|_| unit(0)).collect(), edges: Default::default(), fields: vec![field("u")] };
    for i in 0..3 {
        chain.edges.push(edge(i, i + 1, Kind::Flux, (1, 1)));
        chain.edges.push(edge(i + 1, i, Kind::Flux, (1, 1)));
    }
    chain.edges.sort();
    chain.units[0].pin = Some("d0".to_string());
    chain.units[3].pin = Some("d1".to_string());
    // halves do not fit the small device, three units and one do: the memory can be kept, the missing network not
    let apart = Supply::from_networks(vec![dev(0, 1 << 20), dev(1, 30)], vec![], &[]);
    assert_eq!(code(&chain, &apart), ErrorCode::TopologyDisconnected);
    // no assignment fits the memory at all: that rule comes first
    let tiny = Supply::from_networks(vec![dev(0, 30), dev(1, 30)], vec![], &[]);
    assert_eq!(code(&chain, &tiny), ErrorCode::InfeasibleMemory);
}

fn timed_chain(n: usize, timescale: &[(u128, u128)], strength: &[(u128, u128)]) -> Demand {
    use dyne_split::coupling::Timescale;
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: (0..n).map(|_| unit(0)).collect(), edges: Default::default(), fields: vec![field("u")] };
    for i in 0..n - 1 {
        for (a, b) in [(i, i + 1), (i + 1, i)] {
            let mut e = edge(a, b, Kind::Flux, strength[i]);
            e.timescale_s = Timescale::Seconds(ratio(timescale[i].0, timescale[i].1));
            d.edges.push(e);
        }
    }
    d.edges.sort();
    d
}

/// Realtime mode: only edges slow against the latency are cut, and among those the cut with the smallest
/// strength times latency over time scale is taken, however the step time comes out; a deadline or a network
/// that cannot be kept stops the split with its own error.
#[test]
fn realtime_mode_cuts_slow_weak_edges_within_deadline_latency_and_bandwidth() {
    use dyne_split::error::ErrorCode;
    // a chain of 8 on two devices 1 ms apart; edges act within 1 s, the edge 2-3 within 5 ms only
    let mut slow = [(1, 1); 7];
    slow[2] = (5, 1000);
    let mut strength = [(1, 1); 7];
    strength[4] = (1, 100);
    let d = timed_chain(8, &slow, &strength);
    let s = wired(2);
    let mut rt = Settings { mode: Mode::Realtime, parts: Parts::Auto, ..Settings::default() };
    // parts = auto: everything on one device has no error of cutting at all
    let one = match_split(&d, &s, &rt).unwrap();
    assert_eq!((one.parts.len(), one.objective.e_cut), (1, 0));
    // parts = all: the weak edge 4-5 is cut although 3-4 would halve the compute; the split is outside the tolerance
    rt.parts = Parts::All;
    rt.set("balance_tolerance", "0.5").unwrap();
    let m = match_split(&d, &s, &rt).unwrap();
    assert_eq!(m.device, vec![0, 0, 0, 0, 0, 1, 1, 1]);
    assert!(m.objective.e_cut > 0);
    let exact = match_split(&d, &s, &Settings { balance_tolerance: (1, 2), ..Settings::default() }).unwrap();
    assert_eq!(exact.device, vec![0, 0, 0, 0, 1, 1, 1, 1]);
    assert_eq!(exact.objective.e_cut, 0);

    // every edge acts within 5 ms: 10 times the latency of 1 ms is more, no edge may be cut
    let fast = timed_chain(8, &[(5, 1000); 7], &[(1, 1); 7]);
    assert_eq!(match_split(&fast, &s, &rt).unwrap_err().code, ErrorCode::InfeasibleLatency);
    rt.set("latency_factor", "5").unwrap();
    assert_eq!(match_split(&fast, &s, &rt).unwrap().parts.len(), 2);
    rt.set("latency_factor", "10").unwrap();
    // with parts = auto one device takes it all
    rt.parts = Parts::Auto;
    assert_eq!(match_split(&fast, &s, &rt).unwrap().parts.len(), 1);
    rt.parts = Parts::All;

    // the deadline: units of compute 10 at 1000 Hz need 10 000 per second each; a device of 30 000 holds three
    let mut weak = wired(2);
    weak.devices[0].flops = 30_000;
    weak.devices[1].flops = 30_000;
    let e = match_split(&d, &weak, &rt).unwrap_err();
    assert_eq!(e.code, ErrorCode::InfeasibleCompute);
    weak.devices[0].flops = 50_000;
    assert_eq!(match_split(&d, &weak, &rt).unwrap().device, vec![0, 0, 0, 0, 0, 1, 1, 1]);
    // a deadline given as a setting replaces one over the rate: 1/2000 s holds two and a half units of the first
    rt.set("deadline_s", "1/2000").unwrap();
    assert_eq!(match_split(&d, &weak, &rt).unwrap_err().code, ErrorCode::InfeasibleCompute);
    rt.set("deadline_s", "none").unwrap();

    // the bandwidth: 4 bytes each way 1000 times a second are 64 000 bit/s; a wired network of 60 000 is too thin
    let mut thin = Supply::uniform(2, 20_000_000, 1 << 20, 60_000, 1_000_000);
    assert_eq!(match_split(&d, &thin, &rt).unwrap_err().code, ErrorCode::InfeasibleBandwidth);
    // in synchronous mode the same network only makes the step longer
    assert_eq!(match_split(&d, &thin, &Settings::default()).unwrap().parts.len(), 2);
    thin.networks[0].capacity_bps = 64_000;
    assert_eq!(match_split(&d, &thin, &rt).unwrap().parts.len(), 2);
}

/// Devices that no network joins: the group with the largest sum of speeds is used and the others are recorded
/// as unreachable, without an error; only when that group cannot hold the model is the missing network named.
#[test]
fn of_devices_no_network_joins_the_fastest_group_is_used() {
    use dyne_split::error::ErrorCode;
    let dev = |i: usize, flops: u64, memory_bytes: u64| SupplyDevice { id: format!("d{i}"), flops, memory_bytes, cloud: false, sensors: vec![], class: dyne_split::device_map::DeviceClass::Cpu, numeric: dyne_split::device_map::Numeric::F64, zone: None, pos: None, alive: true, parts: true };
    let net = SupplyNetwork { id: "pair".to_string(), wireless: false, capacity_bps: 100_000_000, latency_ns: 1_000_000, energy_j_per_bit: ratio(1, 1_000_000_000) };
    let d = grid(4, 4, Some((1, 1)), Some((1, 1)), false);
    // d0 alone is faster than any other device, d1 and d2 together are faster than d0
    let s = Supply::from_networks(vec![dev(0, 30_000_000, 1 << 20), dev(1, 20_000_000, 1 << 20), dev(2, 20_000_000, 1 << 20)], vec![net.clone()], &[vec![1, 2]]);
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!(sizes(&m), vec![8, 8]);
    assert_eq!((m.unused_devices.clone(), m.unreachable_devices.clone()), (vec![0], vec![0]));
    assert!(m.device.iter().all(|&x| x == 1 || x == 2));
    // two devices and no network at all: everything on the first when it fits ...
    let alone = Supply::from_networks(vec![dev(0, 20_000_000, 1 << 20), dev(1, 20_000_000, 1 << 20)], vec![], &[]);
    let m = match_split(&d, &alone, &Settings::default()).unwrap();
    assert_eq!((m.parts.len(), m.unreachable_devices.clone()), (1, vec![1]));
    // ... and the missing network is the error when it takes both to hold the model
    let small = Supply::from_networks(vec![dev(0, 20_000_000, 200), dev(1, 20_000_000, 200)], vec![], &[]);
    assert_eq!(match_split(&d, &small, &Settings::default()).unwrap_err().code, ErrorCode::TopologyDisconnected);
}

/// The communication's power: a budget that no split keeps stops with its own error, and a positive weight adds
/// the power to what the splits are compared by (REQ-MAP-6).
#[test]
fn a_power_budget_limits_the_split_and_an_energy_weight_counts_the_power() {
    use dyne_split::error::ErrorCode;
    // 8 heavy units in a chain; 4 bytes each way 1000 times a second are 64 000 bit/s
    let mut d = timed_chain(8, &[(1, 1); 7], &[(1, 1); 7]);
    for u in d.units.iter_mut() {
        u.compute = 1_000_000;
    }
    let mut s = wired(2);
    s.networks[0].energy_j_per_bit = ratio(1, 1_000_000_000);
    // 64 000 bit/s at 1 nJ per bit are 64 microwatts
    let mut settings = Settings::default();
    settings.set("power_budget_w", "0.00001").unwrap();
    let e = match_split(&d, &s, &settings).unwrap_err();
    assert_eq!(e.code, ErrorCode::InfeasiblePower);
    settings.set("power_budget_w", "0.0001").unwrap();
    assert_eq!(match_split(&d, &s, &settings).unwrap().parts.len(), 2);
    settings.set("power_budget_w", "none").unwrap();

    // parts = auto: two devices halve the step of 0.4 s; 64 microwatts weigh 0.064 s at 1000 s/W and 0.64 s at 10 000
    settings.parts = Parts::Auto;
    assert_eq!(match_split(&d, &s, &settings).unwrap().objective.weighted, 0);
    settings.set("energy_weight", "1000").unwrap();
    let two = match_split(&d, &s, &settings).unwrap();
    assert_eq!(two.parts.len(), 2);
    // 0.2 s of compute, 1 ms of latency, 3.2 microseconds of transfer, and 0.064 s for the power
    assert!(two.objective.weighted > two.objective.t_as && two.objective.weighted - two.objective.t_as >= 63_999_999_000_000_000 && two.objective.weighted - two.objective.t_as <= 64_000_000_000_000_000);
    settings.set("energy_weight", "10000").unwrap();
    assert_eq!(match_split(&d, &s, &settings).unwrap().parts.len(), 1);
}

/// A unit that reads a sensor goes to a device with that sensor: in the unit's zone when it has one, else the
/// nearest; every unit and sensor without such a device is named (REQ-MAP-9).
#[test]
fn sensor_units_go_to_the_device_of_their_zone_or_the_nearest_one() {
    let mut s = wired(3);
    for (i, d) in s.devices.iter_mut().enumerate() {
        d.sensors = vec!["thermo".to_string()];
        d.zone = Some(format!("room{i}"));
        d.pos = Some([i as f64 * 10.0, 0.0, 0.0]);
    }
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: (0..6).map(|_| unit(0)).collect(), edges: Default::default(), fields: vec![field("u")] };
    // unit 0 reads the sensor of room 2; unit 1 has no zone and stands at x = 11, nearest to the device at x = 10
    d.units[0].sensor = Some("thermo".to_string());
    d.units[0].zone = Some("room2".to_string());
    d.units[1].sensor = Some("thermo".to_string());
    d.units[1].pos = Some([11.0, 0.0, 0.0]);
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!((m.device[0], m.device[1]), (2, 1));
    // a zone without a device that has the sensor, and a sensor nobody has: both are named
    d.units[0].zone = Some("attic".to_string());
    d.units[5].sensor = Some("lidar".to_string());
    let e = match_split(&d, &s, &Settings::default()).unwrap_err();
    assert_eq!(e.code.as_str(), "E_NO_SENSOR_DEVICE");
    let text = e.to_json();
    assert!(text.contains(r#""missing":[{"sensor":"thermo","unit":0},{"sensor":"lidar","unit":5}]"#), "{text}");
}

/// Devices joined only through a hub: no interface is relayed through the hub between two leaves when every
/// interface can be between the hub and a leaf (REQ-MAP-2).
#[test]
fn on_a_star_of_devices_no_interface_is_relayed() {
    let dev = |i: usize| SupplyDevice { id: format!("d{i}"), flops: 20_000_000, memory_bytes: 1 << 20, cloud: false, sensors: vec![], class: dyne_split::device_map::DeviceClass::Cpu, numeric: dyne_split::device_map::Numeric::F64, zone: None, pos: None, alive: true, parts: true };
    let net = |i: usize| SupplyNetwork { id: format!("n{i}"), wireless: false, capacity_bps: 100_000_000, latency_ns: 1_000_000, energy_j_per_bit: ratio(1, 1_000_000_000) };
    let s = Supply::from_networks((0..4).map(dev).collect(), (1..4).map(net).collect(), &[vec![0, 1], vec![0, 2], vec![0, 3]]);
    let d = grid(16, 1, Some((1, 1)), None, false);
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!(m.parts.len(), 4);
    for i in &m.interfaces {
        assert_eq!(i.networks.len(), 1, "interface {} between parts {} and {} is relayed: {:?}", i.id, i.a, i.b, i.link);
    }
}

/// With positions on units and devices, splits that are equal in everything else are told apart by the sum of
/// the distances from the units to their devices (after the third tie rule, REQ-MAP-4).
#[test]
fn equal_splits_are_told_apart_by_the_distance_to_the_devices() {
    let mut d = grid(8, 1, Some((1, 1)), None, false);
    for (i, u) in d.units.iter_mut().enumerate() {
        u.pos = Some([i as f64, 0.0, 0.0]);
    }
    // the first device of the map stands at the far end
    let mut s = wired(2);
    s.devices[0].pos = Some([7.0, 0.0, 0.0]);
    s.devices[1].pos = Some([0.0, 0.0, 0.0]);
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!(m.device, vec![1, 1, 1, 1, 0, 0, 0, 0]);
    let near = evaluate_assignment(&d, &s, &Settings::default(), &[1, 1, 1, 1, 0, 0, 0, 0]).unwrap();
    let far = evaluate_assignment(&d, &s, &Settings::default(), &[0, 0, 0, 0, 1, 1, 1, 1]).unwrap();
    // 0 + 1 + 2 + 3 metres on each side, against 7 + 6 + 5 + 4
    assert_eq!((near.distance, far.distance), (12_000_000, 44_000_000));
    assert_eq!((near.t_exact, near.cut_strength_bytes, near.bytes, near.deviation), (far.t_exact, far.cut_strength_bytes, far.bytes, far.deviation));
    // without positions the deterministic rule alone decides
    s.devices[0].pos = None;
    s.devices[1].pos = None;
    assert_eq!(match_split(&d, &s, &Settings::default()).unwrap().device, vec![0, 0, 0, 0, 1, 1, 1, 1]);
}

/// A device in the cloud holds only units whose couplings are all slow against the way to it; when no unit is,
/// it is left out and recorded, without an error (REQ-MAP-10).
#[test]
fn the_cloud_holds_only_what_is_slow_against_the_way_to_it() {
    let dev = |i: usize, cloud: bool| SupplyDevice { id: format!("d{i}"), flops: 20_000_000, memory_bytes: 1 << 20, cloud, sensors: vec![], class: dyne_split::device_map::DeviceClass::Cpu, numeric: dyne_split::device_map::Numeric::F64, zone: None, pos: None, alive: true, parts: true };
    let net = |id: &str, latency_ns: u64| SupplyNetwork { id: id.to_string(), wireless: false, capacity_bps: 100_000_000, latency_ns, energy_j_per_bit: ratio(1, 1_000_000_000) };
    // two devices on site 1 ms apart; the cloud is 50 ms from the second
    let s = Supply::from_networks(vec![dev(0, false), dev(1, false), dev(2, true)], vec![net("site", 1_000_000), net("wan", 50_000_000)], &[vec![0, 1], vec![1, 2]]);
    // edges 0-1 ... 5-6 act within 0.1 s (less than 10 x 50 ms), edges 6-7 ... 10-11 within 10 s
    let mut timescale = [(1, 10); 11];
    for t in timescale.iter_mut().skip(6) {
        *t = (10, 1);
    }
    let d = timed_chain(12, &timescale, &[(1, 1); 11]);
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!(m.parts.len(), 3);
    let in_cloud: Vec<usize> = (0..12).filter(|&u| m.device[u] == 2).collect();
    assert!(!in_cloud.is_empty() && in_cloud.iter().all(|&u| u >= 7), "{in_cloud:?}");
    // every coupling fast: nothing may go to the cloud, the two devices on site share the model
    let fast = timed_chain(12, &[(1, 10); 11], &[(1, 1); 11]);
    let m = match_split(&fast, &s, &Settings::default()).unwrap();
    assert_eq!((m.parts.len(), m.ruled_out_devices.clone(), m.unused_devices.clone()), (2, vec![2], vec![2]));
    // with parts = auto a much faster cloud does not take the whole model either: the way is measured to the
    // site although no device there would be in use
    let mut far = s.clone();
    far.devices[2].flops *= 1000;
    let auto = Settings { parts: Parts::Auto, ..Settings::default() };
    let m = match_split(&fast, &far, &auto).unwrap();
    assert!(m.device.iter().all(|&x| x != 2), "{:?}", m.device);
    // all of a model whose couplings are slow enough may go there
    let slow = timed_chain(12, &[(10, 1); 11], &[(1, 1); 11]);
    assert_eq!(match_split(&slow, &far, &auto).unwrap().device, vec![2; 12]);
}

/// Fields computed one after the other (the layers of a network): every cut link on a path needs its own
/// exchange within the step, so the latency counts once per such exchange (24.1 item 16).
#[test]
fn layers_cut_one_after_the_other_pay_the_latency_once_per_cut() {
    // three layers of four units, each unit reading every unit of the layer before
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: (0..12).map(|u| unit(u / 4)).collect(), edges: Default::default(), fields: vec![field("layer 0"), field("layer 1"), field("layer 2")] };
    for layer in 0..2 {
        for a in 0..4 {
            for b in 0..4 {
                d.edges.push(edge(layer * 4 + a, (layer + 1) * 4 + b, Kind::Info, (1, 1)));
            }
        }
    }
    d.edges.sort();
    let s = wired(3);
    let auto = Settings { parts: Parts::Auto, ..Settings::default() };
    let one = evaluate_assignment(&d, &s, &auto, &[0; 12]).unwrap();
    let two = evaluate_assignment(&d, &s, &auto, &[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]).unwrap();
    let three = evaluate_assignment(&d, &s, &auto, &[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]).unwrap();
    assert_eq!((one.rounds, two.rounds, three.rounds), (1, 1, 2));
    // the middle device: 4 units of compute 10 at 20 MHz, 16 values of 4 bytes each way... and 1 ms of latency twice
    let transfer_and_compute = |o: &Objective, rounds: u128| o.t_as - rounds * 1_000_000_000_000_000;
    assert!(transfer_and_compute(&three, 2) < 1_000_000_000_000_000 && transfer_and_compute(&two, 1) < 1_000_000_000_000_000);
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!(m.objective.rounds, 2);
}

/// What the devices and the memory limits decided is still told: on identical devices with room for everything
/// neither did (known without matching again), a device too small for its half did.
#[test]
fn what_devices_and_memory_decided_is_told_with_and_without_matching_again() {
    let d = grid(8, 6, Some((1, 1)), Some((1, 1)), false);
    let m = match_split(&d, &wired(3), &Settings::default()).unwrap();
    assert_eq!((m.device_dependent, m.capacity_dependent), (Some(false), Some(false)));
    // 48 units of 16 bytes: the first device holds 10 units and their halo at most
    let mut small = wired(3);
    small.devices[0].memory_bytes = 200;
    let m = match_split(&d, &small, &Settings::default()).unwrap();
    assert_eq!((m.device_dependent, m.capacity_dependent), (Some(true), Some(true)));
    assert!(m.device.iter().filter(|&&x| x == 0).count() <= 10);
}

/// A device that the mandatory rules leave without a unit is left out and recorded, with parts = all too
/// (24.1 item 6): here a device too small for any unit.
#[test]
fn a_device_that_can_hold_no_unit_is_left_out_and_recorded() {
    let d = grid(8, 1, Some((1, 1)), None, false);
    let mut s = wired(3);
    s.devices[1].memory_bytes = 8;
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!((m.parts.len(), m.ruled_out_devices.clone(), m.unused_devices.clone()), (2, vec![1], vec![1]));
    assert_eq!(m.device, vec![0, 0, 0, 0, 2, 2, 2, 2]);
}

/// parts = auto tries several numbers of devices: when none works, the failure that got furthest through the
/// rules is reported, not that of the first number tried.
#[test]
fn with_parts_auto_the_failure_that_got_furthest_is_reported() {
    use dyne_split::error::ErrorCode;
    // one device cannot hold the chain; two can, but every edge is too fast for the latency between them
    let mut d = timed_chain(8, &[(5, 1000); 7], &[(1, 1); 7]);
    for u in d.units.iter_mut() {
        u.memory = 200_000;
    }
    let rt = Settings { mode: Mode::Realtime, parts: Parts::Auto, ..Settings::default() };
    assert_eq!(match_split(&d, &wired(2), &rt).unwrap_err().code, ErrorCode::InfeasibleLatency);
}

/// Weights that several units use are held once by every device that has one of the units: they count in the
/// parts' memory, and a group that fits no device with them is refused.
#[test]
fn shared_weights_count_once_on_every_device_that_uses_them() {
    let chain = grid(8, 1, Some((1, 1)), None, false);
    let mut d = chain.clone();
    let s = wired(2);
    let plain = match_split(&d, &s, &Settings::default()).unwrap();
    // units 0 to 5 use 1000 bytes, units 6 and 7 use 500: the first weights are on both devices
    d.shared = vec![DemandShared { bytes: 1000, units: vec![(0, 5)] }, DemandShared { bytes: 500, units: vec![(6, 7)] }];
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!(m.device, plain.device);
    assert_eq!(m.device, [0, 0, 0, 0, 1, 1, 1, 1]);
    let memory = |m: &Matching| -> Vec<u64> { m.parts.iter().map(|p| p.memory_bytes).collect() };
    let p = memory(&plain);
    assert_eq!(memory(&m), [p[0] + 1000, p[1] + 1500]);
    // devices with room for the units and one of the two weights, not for both: the split moves to 6 | 2
    let mut small = s.clone();
    for x in small.devices.iter_mut() {
        x.memory_bytes = 1300;
    }
    let settings = Settings { balance_tolerance: (1, 2), ..Settings::default() };
    let m = match_split(&d, &small, &settings).unwrap();
    assert_eq!(m.device, [0, 0, 0, 0, 0, 0, 1, 1]);
    assert_eq!(match_split(&chain, &small, &settings).unwrap().device, plain.device);
    // the public count is the parts' own
    assert_eq!(d.part_memory(&m.part, 2), memory(&m));
    // weights no device has room for
    d.shared[0].bytes = 2000;
    assert_eq!(match_split(&d, &small, &settings).unwrap_err().code.as_str(), "E_INFEASIBLE_MEMORY");
}

/// A unit that holds two values, one read by unit 1 and one by unit 2, sends both to a device that has both
/// readers and one to a device that has one of them; the plan's interface says the same.
#[test]
fn different_values_of_one_unit_are_each_sent_once() {
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: (0..3).map(|_| unit(0)).collect(), edges: vec![edge(0, 1, Kind::Info, (1, 1)), edge(0, 2, Kind::Info, (1, 1))].into(), fields: vec![field("u")] };
    let s = wired(3);
    let set = Settings { parts: Parts::Auto, ..Settings::default() };
    let bytes = |d: &Demand, a: &[usize]| evaluate_assignment(d, &s, &set, a).unwrap().bytes;
    assert_eq!((bytes(&d, &[0, 1, 1]), bytes(&d, &[0, 1, 2]), bytes(&d, &[0, 0, 1])), (4, 8, 4));
    d.sends = [(4, 1), (4, 2)].map(|(b, r)| DemandSends { src: 0, bytes: b, readers: vec![(r, r)], passing: 0, returned: 0 }).to_vec();
    assert_eq!((bytes(&d, &[0, 1, 1]), bytes(&d, &[0, 1, 2]), bytes(&d, &[0, 0, 1])), (8, 8, 4));
    // the readers fixed to one device, the sender to another
    d.units[0].pin = Some("node0".to_string());
    d.units[1].pin = Some("node1".to_string());
    d.units[2].pin = Some("node1".to_string());
    let m = match_split(&d, &wired(2), &Settings::default()).unwrap();
    assert_eq!((m.interfaces.len(), m.interfaces[0].a_to_b.bytes, m.interfaces[0].b_to_a.bytes, m.objective.bytes), (1, 8, 0, 8));
}

/// Every device must get a unit it may hold: when units with sensors leave some devices nothing they may hold,
/// that is seen before searching, and the slowest such device is left out.
#[test]
fn devices_that_cannot_all_get_a_unit_are_seen_before_the_search() {
    // three devices without the sensor compete for the two units that need none
    let mut s = wired(5);
    for (i, d) in s.devices.iter_mut().enumerate() {
        d.flops -= 1000 * i as u64;
        if i >= 3 {
            d.sensors = vec!["thermo".to_string()];
        }
    }
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: (0..6).map(|_| unit(0)).collect(), edges: Default::default(), fields: vec![field("u")] };
    for u in d.units.iter_mut().skip(2) {
        u.sensor = Some("thermo".to_string());
    }
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!((m.parts.len(), m.unused_devices.clone()), (4, vec![2]));
    // one that can only be served by handing groups on: the first device may take unit 0 or 1, the second only 0
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: (0..2).map(|_| unit(0)).collect(), edges: Default::default(), fields: vec![field("u")] };
    d.units[1].sensor = Some("thermo".to_string());
    let mut s = wired(2);
    s.devices[0].flops += 1;
    s.devices[0].sensors = vec!["thermo".to_string()];
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert_eq!((m.device.clone(), m.unused_devices.len()), (vec![1, 0], 0));
}

/// Chains that exchange nothing with each other, numbered stage by stage: a run of consecutive units cuts every
/// chain, so only a split that keeps whole chains fits the devices' memory. It is found.
#[test]
fn a_split_that_fits_only_with_whole_chains_is_found() {
    let chains = 301;
    let mut units: Vec<DemandUnit> = (0..3 * chains).map(|_| unit(0)).collect();
    units.iter_mut().for_each(|u| u.memory = 324);
    let mut d = Demand { shared: vec![DemandShared { bytes: 1204, units: vec![(chains, 2 * chains - 1)] }], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units, edges: Default::default(), fields: vec![field("u")] };
    for c in 0..2 * chains {
        d.edges.push(DemandEdge { bytes: 324, ..edge(c, c + chains, Kind::Info, (1, 1)) });
    }
    d.edges.sort();
    // a third of the chains and the weights are about 98.6 kB; 117 000 bytes may be used
    let s = Supply::uniform(3, 20_000_000, 130_000, 100_000_000, 1_000_000);
    let m = match_split(&d, &s, &Settings::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(m.parts.len(), 3);
    assert!(m.parts.iter().all(|p| p.memory_bytes <= 117_000));
    assert!((0..2 * chains).all(|c| m.device[c] == m.device[c + chains]), "no chain is cut");
    assert_eq!(match_split(&d, &s, &Settings::default()).unwrap().device, m.device);
    // the same with devices of different sizes, the largest last
    let mut uneven = s.clone();
    for (x, bytes) in uneven.devices.iter_mut().zip([60_000, 90_000, 220_000]) {
        x.memory_bytes = bytes;
    }
    assert!(match_split(&d, &uneven, &Settings::default()).is_ok());
}

/// A memory error says whether it is proved, names the group that no device holds and why it is one group, and
/// lists what was tried where nothing is proved.
#[test]
fn a_memory_error_says_what_does_not_fit_and_whether_that_is_proved() {
    let chain = |memory: &[u64]| {
        let units: Vec<DemandUnit> = memory.iter().map(|&m| DemandUnit { memory: m, ..unit(0) }).collect();
        let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units, edges: Default::default(), fields: vec![field("u")] };
        for i in 1..memory.len() {
            d.edges.push(edge(i - 1, i, Kind::Info, (1, 1)));
        }
        d
    };
    let s = Supply::uniform(2, 20_000_000, 1000, 100_000_000, 1_000_000);
    let details = |d: &Demand| {
        let e = match_split(d, &s, &Settings::default()).unwrap_err();
        assert_eq!(e.code, dyne_split::error::ErrorCode::InfeasibleMemory);
        e.to_json()
    };
    // one unit
    let one = details(&chain(&[10, 901, 10, 10]));
    assert!(one.contains(r#""proved":true"#) && one.contains(r#""group_first_unit":1,"group_rule":"one unit","group_units":1"#) && one.contains(r#""required_bytes":901"#) && one.contains(r#""available_bytes":900"#), "{one}");
    // all together: 2000 bytes for two devices of 900
    let all = details(&chain(&[250; 8]));
    assert!(all.contains(r#""all_devices_together":true"#) && all.contains(r#""required_bytes":2000"#) && all.contains(r#""available_bytes":1800"#), "{all}");
    // three units of 600: 1800 bytes for 1800, but no two of them fit one device; no bound says so
    let none = details(&chain(&[600; 3]));
    assert!(none.contains(r#""proved":false"#) && none.contains("no split was found") && none.contains(r#""tried":["#), "{none}");
}

/// Measured speeds are unrelated numbers: twenty devices whose speeds have no common denominator within 128 bits
/// are matched, exactly and the same way every time.
#[test]
fn twenty_devices_of_unrelated_speeds_are_matched() {
    let d = grid(12, 10, Some((1, 4)), Some((1, 4)), false);
    let mut s = Supply::uniform(20, 20_000_000, 1 << 20, 100_000_000, 100_000);
    for (i, x) in s.devices.iter_mut().enumerate() {
        // no two share a factor worth speaking of
        x.flops = 1_000_000_007 + 104_729 * (i as u64 * i as u64 + 1) + 2 * i as u64;
    }
    let settings = Settings { balance_tolerance: (1, 2), ..Settings::default() };
    let m = match_split(&d, &s, &settings).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!((m.parts.len(), m.t_denominator), (20, 0));
    assert!(matches!(m.objective.t_exact, StepTime::Sum(_)));
    assert!(m.alternatives.iter().all(|a| m.objective <= a.objective));
    let again = match_split(&d, &s, &settings).unwrap();
    assert_eq!((again.device, again.objective), (m.device, m.objective));
    // a chain of four on two devices of which one is twice as fast in both writings of the speeds: with and
    // without a common denominator the split is the same
    let chain = grid(6, 1, Some((1, 4)), None, false);
    let mut two = Supply::uniform(2, 1_000_000, 1 << 20, 100_000_000, 100);
    two.devices[1].flops = 2_000_000;
    let with = match_split(&chain, &two, &settings).unwrap();
    assert!(with.t_denominator > 0);
    let mut odd = two.clone();
    odd.devices.push(SupplyDevice { alive: false, id: "off0".into(), flops: 18_446_744_073_709_551_557, ..two.devices[0].clone() });
    odd.devices.push(SupplyDevice { alive: false, id: "off1".into(), flops: 18_446_744_073_709_551_533, ..two.devices[0].clone() });
    odd.paths.iter_mut().for_each(|r| r.extend([None, None]));
    odd.paths.extend([vec![None, None, None, None], vec![None, None, None, None]]);
    let without = match_split(&chain, &odd, &settings).unwrap();
    assert_eq!((without.t_denominator, &without.device), (0, &with.device));
}

/// Values held only for a time: a device needs room for the largest set alive at one time, its own and the received
/// ones, not for all of them; the first search and the one by memory count alike, and the parts say it.
#[test]
fn values_held_for_a_time_count_only_while_they_are_alive() {
    // eight operators one after the other, each with four units of 100 bytes that the next one reads
    let (ops, wide) = (8usize, 4usize);
    let units: Vec<DemandUnit> = (0..ops * wide).map(|_| DemandUnit { memory: 0, ..unit(0) }).collect();
    let held: Vec<DemandHeld> = (0..ops * wide).map(|u| DemandHeld { unit: u, bytes: 100, first: (u / wide) as u32, last: (u / wide + 1) as u32 }).collect();
    let mut d = Demand { units, held, fields: vec![field("u")], ..Demand::default() };
    for u in 0..(ops - 1) * wide {
        d.edges.push(DemandEdge { bytes: 100, ..edge(u, u + wide, Kind::Info, (1, 1)) });
    }
    d.edges.sort();
    // four chains of 800 bytes, of which 200 are alive at one time: 400 for two chains, 1600 for all their values
    let s = |bytes: u64| Supply::uniform(2, 20_000_000, bytes, 100_000_000, 1_000_000);
    let m = match_split(&d, &s(450), &Settings::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert!((0..(ops - 1) * wide).all(|u| m.device[u] == m.device[u + wide]), "no chain is cut: {:?}", m.device);
    assert_eq!(m.parts.iter().map(|p| p.memory_bytes).collect::<Vec<_>>(), [400, 400]);
    assert_eq!(d.part_memory(&m.part, 2), [400, 400]);
    // the same values in the units' memory do not fit
    let mut all = d.clone();
    all.held.clear();
    all.units.iter_mut().for_each(|u| u.memory = 100);
    assert!(match_split(&all, &s(450), &Settings::default()).is_err());
    // 399 bytes for each device: 800 are alive at one time, and that proves it
    let e = match_split(&d, &s(443), &Settings::default()).unwrap_err().to_json();
    assert!(e.contains(r#""proved":true"#) && e.contains(r#""required_bytes":800"#) && e.contains(r#""available_bytes":796"#), "{e}");
    // a value received is held as long as its sender's: cut after the fourth operator, the second device has the
    // four values of operator 3 beside those of operator 4 at position 4
    let cut: Vec<usize> = (0..ops * wide).map(|u| usize::from(u >= 4 * wide)).collect();
    assert!(evaluate_assignment(&d, &s(889), &Settings::default(), &cut).is_ok());
    assert_eq!(d.part_memory(&cut, 2), [800, 800]);
    let e = evaluate_assignment(&d, &s(888), &Settings::default(), &cut).unwrap_err().to_json();
    assert!(e.contains(r#""required_bytes":800"#), "{e}");
}

/// A regular grid given without positions: its axes are read from the couplings, and the split is at least as good as
/// the even boxes along them (before, it was worse).
#[test]
fn a_grid_without_positions_is_split_along_its_axes() {
    let (nx, ny, nz) = (16i64, 8i64, 4i64);
    let mut d = Demand { units: vec![DemandUnit { compute: 400_000, rate_hz: ratio(1, 1), ..unit(0) }; (nx * ny * nz) as usize], fields: vec![field("u")], ..Demand::default() };
    for k in 0..nx * ny * nz {
        let at = [k % nx, k / nx % ny, k / (nx * ny)];
        // the 18 neighbours across a face or an edge
        for (dx, dy, dz) in (0..27i64).map(|m| (m % 3 - 1, m / 3 % 3 - 1, m / 9 - 1)) {
            let far = dx.abs() + dy.abs() + dz.abs();
            let (x, y, z) = (at[0] + dx, at[1] + dy, at[2] + dz);
            if (1..=2).contains(&far) && (0..nx).contains(&x) && (0..ny).contains(&y) && (0..nz).contains(&z) {
                let to = (x + nx * (y + ny * z)) as usize;
                d.edges.push(DemandEdge { bytes: if far == 1 { 10_240 } else { 128 }, ..edge(k as usize, to, Kind::Info, (1, 18)) });
            }
        }
    }
    d.edges.sort();
    // 32 equal devices on one network, and boxes of 4 by 2 by 2
    let s = Supply::uniform(32, 100_000_000, 1 << 30, 100_000_000, 100_000);
    let boxes: Vec<usize> = (0..nx * ny * nz).map(|k| (k % nx / 4 + 4 * (k / nx % ny / 2) + 16 * (k / (nx * ny) / 2)) as usize).collect();
    let even = evaluate_assignment(&d, &s, &Settings::default(), &boxes).unwrap();
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    assert!(m.objective <= even, "step {} as against {} as for the even boxes; {}", m.objective.t_as, even.t_as, m.label);
}

/// Bytes that only pass through a device need room for the largest message, not for all of them; the traffic counts
/// them all.
#[test]
fn bytes_that_pass_through_need_room_for_one_message() {
    // unit 0 on one device reads from units 1 to 3 on the other: 100 bytes each, all but 10 of them passing
    let mut d = Demand { units: vec![unit(0); 4], fields: vec![field("u")], ..Demand::default() };
    for u in 1..4 {
        d.edges.push(DemandEdge { bytes: 100, ..edge(u, 0, Kind::Info, (1, 1)) });
        d.sends.push(DemandSends { src: u, bytes: 100, readers: vec![(0, 0)], passing: 90, returned: 0 });
    }
    d.units[0].pin = Some("node0".into());
    d.units[1..].iter_mut().for_each(|u| u.pin = Some("node1".into()));
    let s = |bytes: u64| Supply::uniform(2, 20_000_000, bytes, 100_000_000, 1_000_000);
    let m = match_split(&d, &s(1 << 20), &Settings::default()).unwrap();
    // 16 bytes of its own, 10 from each of the three, and one message of 90
    assert_eq!(m.parts.iter().map(|p| p.memory_bytes).collect::<Vec<_>>(), [16 + 30 + 90, 48]);
    assert_eq!(d.part_memory(&m.part, 2), [136, 48]);
    assert_eq!(m.interfaces[0].b_to_a.bytes, 300);
    assert!(match_split(&d, &s(152), &Settings::default()).is_ok() && match_split(&d, &s(150), &Settings::default()).is_err());
    // all of them kept: 316 bytes
    d.sends.iter_mut().for_each(|x| x.passing = 0);
    assert_eq!(d.part_memory(&m.part, 2), [316, 48]);
}

/// Synchronous mode over devices of different number formats: the group with the shortest step is taken, fixed point goes
/// with 64 bits, and a model that needs both groups stops.
#[test]
fn an_exact_split_stays_with_one_number_format() {
    use dyne_split::device_map::Numeric;
    let d = grid(12, 1, Some((1, 4)), None, false);
    let mut s = Supply::uniform(4, 1_000_000, 1 << 20, 100_000_000, 100);
    let formats = [Numeric::F32, Numeric::F64, Numeric::F32, Numeric::Fixed { int_bits: 15, frac_bits: 16 }];
    s.devices.iter_mut().zip(formats).for_each(|(x, f)| x.numeric = f);
    let settings = Settings::default();
    let used = |m: &Matching| m.parts.iter().map(|p| p.device).collect::<Vec<_>>();
    // two groups of two, equally fast: the one with the first device
    let m = match_one_format(&d, &s, &settings).unwrap();
    assert_eq!((used(&m), &m.other_format_devices[..]), (vec![0, 2], &[1, 3][..]));
    assert_eq!(match_split(&d, &s, &settings).unwrap().parts.len(), 4);
    // the other one when it is faster
    s.devices[3].flops = 3_000_000;
    let m = match_one_format(&d, &s, &Settings { balance_tolerance: (1, 2), ..settings.clone() }).unwrap();
    assert_eq!((used(&m), &m.other_format_devices[..]), (vec![1, 3], &[0, 2][..]));
    // realtime mode takes all
    assert_eq!(match_one_format(&d, &s, &Settings { mode: Mode::Realtime, balance_tolerance: (1, 2), ..settings.clone() }).unwrap().parts.len(), 4);
    // units fixed to devices of both groups
    let mut both = d.clone();
    both.units[0].pin = Some("node0".into());
    both.units[11].pin = Some("node1".into());
    let e = match_one_format(&both, &s, &settings).unwrap_err();
    assert_eq!(e.code.as_str(), "E_MODE_UNSUPPORTED", "{}", e.to_json());
    assert!(e.to_json().contains("f32") && e.to_json().contains("f64"));
    // a model that fits no group and not all together keeps its own error
    s.devices.iter_mut().for_each(|x| x.memory_bytes = 10);
    assert_eq!(match_one_format(&d, &s, &settings).unwrap_err().code.as_str(), "E_INFEASIBLE_MEMORY");
}

/// Units and devices that have only a zone: a unit starts on a device of its zone, and a zone's units are divided
/// among its devices; a unit without a device in its zone still gets one.
#[test]
fn zones_place_units_where_there_are_no_positions() {
    // two zones of eight units, taken turn by turn, that exchange nothing: only the zones tell them apart
    let mut d = Demand { units: vec![unit(0); 16], fields: vec![field("u")], ..Demand::default() };
    for (u, x) in d.units.iter_mut().enumerate() {
        x.zone = Some(["hall", "yard"][u % 2].to_string());
    }
    let mut s = Supply::uniform(4, 20_000_000, 1 << 20, 100_000_000, 1_000_000);
    for (i, x) in s.devices.iter_mut().enumerate() {
        x.zone = Some(["yard", "hall", "hall", "yard"][i].to_string());
    }
    let settings = Settings { parts: Parts::All, ..Settings::default() };
    let all = candidates(&d, &s, &settings).unwrap();
    let first = &all.iter().find(|c| c.0 == "every unit on its nearest device").expect("the first placement").2;
    assert!((0..16).all(|u| s.devices[first[u]].zone == d.units[u].zone), "{first:?}");
    assert!((0..4).all(|k| first.iter().filter(|&&x| x == k).count() == 4), "{first:?}");
    // a zone without a device, and devices without any place
    d.units[0].zone = Some("roof".to_string());
    s.devices[3].zone = None;
    assert!(match_split(&d, &s, &settings).is_ok());
    // without zones on the units there is no such placement
    d.units.iter_mut().for_each(|x| x.zone = None);
    assert!(candidates(&d, &s, &settings).unwrap().iter().all(|c| !c.0.contains("nearest device")));
}

#[test]
fn settings_read_small_quantities_as_the_device_map_does() {
    let mut s = Settings::default();
    for key in ["deadline_s", "power_budget_w", "energy_weight"] {
        s.set(key, "1e-15").unwrap_or_else(|e| panic!("{key}: {}", e.to_json()));
    }
    let small = ratio(1, 1_000_000_000_000_000);
    assert_eq!((s.deadline_s, s.power_budget_w, s.energy_weight), (Some(small), Some(small), small));
    assert_eq!(Settings::from_canonical(&s.canonical()).unwrap(), s);
    for (key, wrong) in [("deadline_s", "0"), ("deadline_s", "-1"), ("power_budget_w", "x"), ("energy_weight", "1e")] {
        assert!(s.set(key, wrong).is_err(), "{key} {wrong}");
    }
}

/// The first tie rule is exact between the last candidates: two sums that differ by less than the search's fixed
/// point holds are told apart.
#[test]
fn equal_step_times_are_told_apart_by_the_exact_strengths() {
    // four units in a ring, fixed so that two splits remain: {0, 1} and {2, 3}, or {0, 3} and {1, 2}; both cut two
    // edges of equal bytes, and the strengths differ far below 2^-64
    let tiny = 1u128 << 80;
    for (weak, expected) in [((1, 2), [0, 0, 1, 1]), ((0, 1), [0, 1, 1, 0])] {
        let mut d = Demand { units: vec![unit(0); 4], fields: vec![field("u")], ..Demand::default() };
        d.units[0].pin = Some("node0".into());
        d.units[2].pin = Some("node1".into());
        for (a, b) in [(0usize, 1usize), (1, 2), (2, 3), (0, 3)] {
            let strength = if (a, b) == weak { (tiny - 1, 4 * tiny) } else { (tiny, 4 * tiny) };
            for (s, t) in [(a, b), (b, a)] {
                d.edges.push(edge(s, t, Kind::Info, strength));
            }
        }
        d.edges.sort();
        let m = match_split(&d, &Supply::uniform(2, 20_000_000, 1 << 20, 100_000_000, 1_000_000), &Settings::default()).unwrap();
        assert_eq!(m.device, expected, "weak edge {weak:?}");
    }
}

fn with_memory(memory: &[u64], flops: &[u64]) -> Supply {
    let mut s = Supply::uniform(memory.len(), 1_000_000_000, 1, 100_000_000, 1_000_000);
    for (d, (&m, &f)) in s.devices.iter_mut().zip(memory.iter().zip(flops)) {
        (d.memory_bytes, d.flops) = (m, f);
    }
    s
}

fn units_of(memory: &[u64]) -> Demand {
    Demand { units: memory.iter().map(|&m| DemandUnit { memory: m, rate_hz: ratio(1, 1), ..unit(0) }).collect(), fields: vec![field("u")], ..Default::default() }
}

/// A unit that its device is too small for has no place, however much room the others have (REQ-SP-6): the split
/// stops and says what is missing, for a fixed device and for a sensor.
#[test]
fn a_unit_too_large_for_the_only_device_it_may_be_on_stops_the_split() {
    let settings = Settings { memory_share: (1, 1), ..Settings::default() };
    let s = with_memory(&[1000, 100], &[1_000_000_000; 2]);
    for parts in [Parts::All, Parts::Auto] {
        let settings = Settings { parts, ..settings.clone() };
        let stops = |d: &Demand, s: &Supply| {
            let e = match_split(d, s, &settings).unwrap_err();
            let json = e.to_json();
            assert_eq!(e.code.as_str(), "E_INFEASIBLE_MEMORY", "{json}");
            assert!(json.contains("500") && json.contains("100") && json.contains("\"proved\":true"), "{json}");
        };
        let mut d = units_of(&[8, 500, 8]);
        d.units[1].pin = Some("node1".to_string());
        stops(&d, &s);
        // with a second unit that does fit there, the device stays in use
        d.units[0].pin = Some("node1".to_string());
        stops(&d, &s);
        // the same by a sensor that only the small device has
        let mut d = units_of(&[8, 500, 8]);
        d.units[1].sensor = Some("camera".to_string());
        let mut with_camera = s.clone();
        with_camera.devices[1].sensors.push("camera".to_string());
        stops(&d, &with_camera);
        // a sensor that is there, but in another zone, is said to be there
        d.units[1].zone = Some("hall".to_string());
        with_camera.devices[1].zone = Some("attic".to_string());
        let e = match_split(&d, &with_camera, &settings).unwrap_err();
        assert!(e.code.as_str() == "E_NO_SENSOR_DEVICE" && e.message.contains("in other zones"), "{}", e.to_json());
    }
}

/// The devices are chosen by speed, but a group that only a slow device can hold brings that device in.
#[test]
fn a_group_that_only_a_slow_device_can_hold_is_placed_there() {
    let mut d = units_of(&[500, 500, 8]);
    (d.units[0].group, d.units[1].group) = (Some(1), Some(1));
    let s = with_memory(&[100, 100, 100_000], &[2_000_000_000, 2_000_000_000, 1_000_000_000]);
    for parts in [Parts::All, Parts::Auto] {
        let m = match_split(&d, &s, &Settings { parts, ..Settings::default() }).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert_eq!((m.device[0], m.device[1]), (2, 2));
    }
    // two such groups that need two such devices
    let mut d = units_of(&[500, 500, 500, 500]);
    for (u, x) in d.units.iter_mut().enumerate() {
        x.group = Some(u as u64 / 2);
    }
    let s = with_memory(&[100, 100, 1200, 1200], &[2_000_000_000, 2_000_000_000, 1_000_000_000, 1_000_000_000]);
    for parts in [Parts::All, Parts::Auto] {
        let m = match_split(&d, &s, &Settings { parts, ..Settings::default() }).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert!(m.device[0] == m.device[1] && m.device[2] == m.device[3] && m.device[0] != m.device[2] && m.device[0] >= 2 && m.device[2] >= 2);
    }
}

/// Small random problems against every assignment there is: a split is found exactly when one exists, it keeps the
/// mandatory rules, and an error that claims a proof is right.
#[test]
fn random_small_problems_are_split_when_any_assignment_keeps_the_rules() {
    let mut state = 20_261_228u64;
    let mut next = |n: u64| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    let (mut found, mut none) = (0, 0);
    for case in 0..800 {
        let n = 2 + next(4) as usize;
        let mut d = units_of(&(0..n).map(|_| [8, 40, 200, 500][next(4) as usize]).collect::<Vec<_>>());
        for u in d.units.iter_mut() {
            u.group = (next(3) == 0).then(|| next(2));
            u.pin = (next(5) == 0).then(|| format!("node{}", next(3)));
        }
        for a in 0..n {
            for b in 0..n {
                if a != b && next(4) == 0 {
                    d.edges.push(edge(a, b, Kind::Info, (1, 1 + next(9) as u128)));
                }
            }
        }
        d.edges.sort();
        if case >= 400 {
            // weights that all units share: every device that is used needs room for them
            d.shared.push(DemandShared { bytes: [10, 60][next(2) as usize], units: vec![(0, n - 1)] });
        }
        let s = with_memory(&[0; 3].map(|_: u64| [100, 300, 700, 1200][next(4) as usize]), &[0; 3].map(|_: u64| 1_000_000_000 * (1 + next(2))));
        for parts in [Parts::Auto, Parts::All] {
            let settings = Settings { parts, memory_share: (1, 1), explain: false, ..Settings::default() };
            // (whether some assignment keeps the rules does not depend on how many devices it uses)
            let mut any = false;
            for code in 0..3usize.pow(n as u32) {
                let a: Vec<usize> = (0..n).map(|u| code / 3usize.pow(u as u32) % 3).collect();
                let kept = d.units.iter().zip(&a).all(|(u, &x)| u.pin.as_ref().is_none_or(|p| *p == s.devices[x].id))
                    && (0..n).all(|u| (0..n).all(|v| d.units[u].group.is_none() || d.units[u].group != d.units[v].group || a[u] == a[v]));
                any |= kept && evaluate_assignment(&d, &s, &Settings { parts: Parts::Auto, ..settings.clone() }, &a).is_ok();
            }
            match match_split(&d, &s, &settings) {
                Ok(m) => {
                    assert!(any, "case {case}: a split where none keeps the rules");
                    assert!(d.units.iter().zip(&m.device).all(|(u, &x)| u.pin.as_ref().is_none_or(|p| *p == s.devices[x].id)), "case {case}: {:?}", m.device);
                    evaluate_assignment(&d, &s, &Settings { parts: Parts::Auto, ..settings.clone() }, &m.device).unwrap();
                    found += 1;
                }
                Err(e) => {
                    assert!(!any, "case {case}, {parts:?}: a split exists, and: {}\n{d:?}\n{:?}", e.to_json(), s.devices.iter().map(|x| (x.memory_bytes, x.flops)).collect::<Vec<_>>());
                    none += 1;
                }
            }
        }
    }
    assert!(found > 400 && none > 200, "{found} {none}");
}

/// The first tie rule holds to the last digit: over all assignments of equal step time the cut with the least sum of
/// strengths is taken, however small the strengths are and however many splits are equal in time.
#[test]
fn the_weakest_cut_is_found_among_many_of_equal_time() {
    let mut d = units_of(&[8; 5]);
    let tiny = |k: u32| (1, 10u128.pow(k));
    for (u, k) in [20, 21, 20, 21, 20].into_iter().enumerate() {
        for (a, b) in [(u, (u + 1) % 5), ((u + 1) % 5, u)] {
            d.edges.push(DemandEdge { bytes: 8, ..edge(a, b, Kind::Info, tiny(k)) });
        }
    }
    d.edges.sort();
    let s = with_memory(&[1 << 20; 2], &[2_000_000_000, 3_000_000_000]);
    let m = match_split(&d, &s, &Settings::default()).unwrap();
    // the two weak couplings, 1-2 and 3-4, are the ones to cut
    assert!(m.device[1] != m.device[2] && m.device[3] != m.device[4] && m.device[2] == m.device[3], "{:?}", m.device);
    // strengths whose product with the bytes leaves 128 bits
    let huge = u128::MAX / 5;
    for (i, big) in [(0usize, true), (1, false)] {
        let mut d = units_of(&[8; 3]);
        for (a, b, k) in [(0, 1, big), (1, 2, !big)] {
            let strength = if k { (huge - 1, huge) } else { (huge - 2, huge) };
            for (x, y) in [(a, b), (b, a)] {
                d.edges.push(DemandEdge { bytes: 8, ..edge(x, y, Kind::Info, strength) });
            }
        }
        d.edges.sort();
        let m = match_split(&d, &with_memory(&[1 << 20; 2], &[1_000_000_000; 2]), &Settings { parts: Parts::All, ..Settings::default() }).unwrap();
        // the weaker coupling is cut
        assert!(if big { m.device[0] == m.device[1] } else { m.device[1] == m.device[2] }, "{i}: {:?}", m.device);
    }
}

/// A message that only passes through is counted in pieces, however long it is.
#[test]
fn a_long_passing_message_needs_room_for_one_piece() {
    let long = 10 * PASSING_PIECE;
    let mut d = units_of(&[16, 16]);
    d.edges.push(DemandEdge { bytes: long + 7, ..edge(1, 0, Kind::Info, (1, 1)) });
    d.sends.push(DemandSends { src: 1, bytes: long + 7, readers: vec![(0, 0)], passing: long, returned: 0 });
    (d.units[0].pin, d.units[1].pin) = (Some("node0".into()), Some("node1".into()));
    let settings = Settings { memory_share: (1, 1), ..Settings::default() };
    let room = 16 + 7 + PASSING_PIECE;
    let m = match_split(&d, &with_memory(&[room, 16], &[1_000_000_000; 2]), &settings).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(m.parts[0].memory_bytes, room);
    assert_eq!(d.part_memory(&m.part, 2), [room, 16]);
    assert_eq!(match_split(&d, &with_memory(&[room - 1, 16], &[1_000_000_000; 2]), &settings).unwrap_err().code.as_str(), "E_INFEASIBLE_MEMORY");
}

/// Two graphs whose only splits leave a device empty because of its memory (24.1 item 6).
#[test]
fn devices_that_the_memory_leaves_empty_do_not_stop_the_split() {
    let shared = |bytes: u64, n: usize| vec![DemandShared { bytes, units: vec![(0, n - 1)] }];
    let info = |d: &mut Demand, e: &[(usize, usize, u64)]| {
        e.iter().for_each(|&(a, b, bytes)| d.edges.push(DemandEdge { bytes, ..edge(a, b, Kind::Info, (1, 1)) }));
        d.edges.sort();
    };
    let mut d = units_of(&[20, 1, 0, 1, 20]);
    for (u, compute) in [10, 30, 30, 1, 30].into_iter().enumerate() {
        d.units[u].compute = compute;
    }
    d.units[2..].iter_mut().for_each(|u| u.sensor = Some("cam".into()));
    (d.units[2].zone, d.units[4].zone, d.units[3].group) = (Some("p".into()), Some("p".into()), Some(1));
    info(&mut d, &[(0, 1, 1), (1, 0, 1), (1, 2, 1), (2, 1, 1), (2, 3, 1), (3, 2, 4), (3, 4, 1), (4, 3, 4)]);
    d.shared = shared(10, 5);
    let mut s = with_memory(&[120, 10, 90], &[2000, 2000, 1000]);
    for (x, zone) in s.devices.iter_mut().zip(["q", "p", "p"]) {
        (x.zone, x.sensors) = (Some(zone.into()), vec!["cam".into()]);
    }
    let settings = |parts| Settings { parts, memory_share: (1, 1), ..Settings::default() };
    let m = match_split(&d, &s, &settings(Parts::Auto)).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert!([2, 4].iter().all(|&u| m.device[u] == 2), "{:?}", m.device);

    let mut d = units_of(&[5, 5, 0]);
    for (u, compute) in [30, 10, 1].into_iter().enumerate() {
        d.units[u].compute = compute;
    }
    (d.units[1].pin, d.units[2].group) = (Some("node2".into()), Some(1));
    info(&mut d, &[(0, 1, 1), (1, 0, 4), (1, 2, 1), (2, 1, 4)]);
    d.shared = shared(60, 3);
    let m = match_split(&d, &with_memory(&[60, 90, 120], &[1000, 2000, 2000]), &settings(Parts::All)).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(m.device[1], 2);
    assert!(m.ruled_out_devices.contains(&0), "{:?}", m.ruled_out_devices);
}

/// Whether identical devices would be split otherwise is known without matching again when the map is one of identical
/// devices, also with a device that is lost: the lost one only shifts the numbers. The answer and the split are those
/// of the same map with one more network that joins nothing, for which the second matching is made.
#[test]
fn a_lost_device_does_not_change_what_is_said_of_identical_devices() {
    let mut chain = units_of(&[16; 13]);
    for (u, x) in chain.units.iter_mut().enumerate() {
        x.compute = 10 + (u as u64 * 7) % 5;
    }
    for u in 0..12 {
        let strength = (1, 2 + (u as u128 * 5) % 7);
        chain.edges.push(edge(u, u + 1, Kind::Info, strength));
        chain.edges.push(edge(u + 1, u, Kind::Info, strength));
    }
    chain.edges.sort();
    let models = [chain, grid(6, 5, Some((1, 4)), Some((1, 4)), false), grid(9, 4, Some((1, 8)), Some((1, 2)), false), grid(24, 1, Some((1, 2)), None, true)];
    for (k, d) in models.iter().enumerate() {
        for n in [3usize, 4, 5] {
            for lost in 0..n {
                let map = |networks: usize| {
                    let base = Supply::uniform(n, 20_000_000, 1 << 20, 100_000_000, 1_000_000);
                    let list: Vec<SupplyNetwork> = (0..networks).map(|i| SupplyNetwork { id: format!("n{i}"), ..base.networks[0].clone() }).collect();
                    let members: Vec<Vec<usize>> = (0..networks).map(|i| if i == 0 { (0..n).filter(|&d| d != lost).collect() } else { Vec::new() }).collect();
                    let mut devices = base.devices.clone();
                    devices[lost].alive = false;
                    Supply::from_networks(devices, list, &members)
                };
                let (one, two) = (match_split(d, &map(1), &Settings::default()).unwrap(), match_split(d, &map(2), &Settings::default()).unwrap());
                assert_eq!((&one.device, one.device_dependent), (&two.device, two.device_dependent), "model {k}, {n} devices, {lost} lost");
                assert_eq!(one.device_dependent, Some(false), "model {k}, {n} devices, {lost} lost");
                // and the split is that of the devices that are left
                let left = match_split(d, &Supply::uniform(n - 1, 20_000_000, 1 << 20, 100_000_000, 1_000_000), &Settings::default()).unwrap();
                assert_eq!(one.device, left.device.iter().map(|&x| x + usize::from(x >= lost)).collect::<Vec<_>>(), "model {k}, {n} devices, {lost} lost");
            }
        }
    }
}

/// Devices alike in all but their number format are not alike: in realtime mode a value between two devices that
/// compute in 32-bit floating point takes 4 bytes, and others 8. What is said of them is what the second matching
/// says, which is made for the same map with one more network that joins nothing.
#[test]
fn devices_of_two_number_formats_are_not_taken_for_identical_ones() {
    use dyne_split::device_map::Numeric;
    // a chain whose ends differ, so that it matters which device takes which end
    let mut chain = units_of(&[16; 13]);
    for (u, x) in chain.units.iter_mut().enumerate() {
        x.compute = 10 + (u as u64 * 7) % 5;
    }
    for u in 0..12 {
        chain.edges.push(edge(u, u + 1, Kind::Info, (1, 2 + (u as u128 * 5) % 7)));
        chain.edges.push(edge(u + 1, u, Kind::Info, (1, 2 + (u as u128 * 5) % 7)));
    }
    chain.edges.sort();
    for (k, mut d) in [chain, grid(6, 5, Some((1, 4)), Some((1, 4)), false), grid(9, 4, Some((1, 8)), Some((1, 2)), false), grid(8, 8, Some((1, 4)), Some((1, 4)), false)].into_iter().enumerate() {
        d.values_in_device_format = true;
        for formats in [&[Numeric::F64, Numeric::F32, Numeric::F64, Numeric::F32][..], &[Numeric::F32, Numeric::F64, Numeric::F64, Numeric::F32], &[Numeric::F32, Numeric::F32, Numeric::F64], &[Numeric::F32, Numeric::F64, Numeric::F32], &[Numeric::F64, Numeric::F64, Numeric::F64]] {
            let n = formats.len();
            let map = |networks: usize| {
                let base = Supply::uniform(n, 20_000_000, 1 << 20, 100_000_000, 1_000);
                let list: Vec<SupplyNetwork> = (0..networks).map(|i| SupplyNetwork { id: format!("n{i}"), ..base.networks[0].clone() }).collect();
                let members: Vec<Vec<usize>> = (0..networks).map(|i| if i == 0 { (0..n).collect() } else { Vec::new() }).collect();
                let mut devices = base.devices.clone();
                devices.iter_mut().zip(formats).for_each(|(x, f)| x.numeric = *f);
                Supply::from_networks(devices, list, &members)
            };
            let settings = Settings { mode: Mode::Realtime, ..Settings::default() };
            let (one, two) = (match_split(&d, &map(1), &settings).unwrap(), match_split(&d, &map(2), &settings).unwrap());
            assert_eq!((&one.device, one.device_dependent), (&two.device, two.device_dependent), "model {k}, {formats:?}");
        }
    }
}

/// Devices that do not answer, wherever they are in the list, change nothing in what is known without matching a
/// second time: `device_dependent` is what the matching over as many equal devices without them says.
#[test]
fn equal_devices_with_some_missing_are_still_equal() {
    let q = Some((1, 4));
    let demands = [grid(24, 16, q, q, false), grid(31, 1, q, None, false), grid(15, 9, q, Some((1, 9)), true)];
    for (i, demand) in demands.iter().enumerate() {
        for n in 3..8usize {
            for missing in [vec![0], vec![n / 2], vec![n - 1], vec![0, n - 1]] {
                if n - missing.len() < 2 {
                    continue;
                }
                let mut supply = wired(n);
                missing.iter().for_each(|&d| supply.devices[d].alive = false);
                let there: Vec<usize> = (0..n).filter(|d| !missing.contains(d)).collect();
                let m = match_split(demand, &supply, &Settings { explain: true, ..Settings::default() }).unwrap();
                let flat = match_split(demand, &wired(there.len()), &Settings { explain: false, ..Settings::default() }).unwrap();
                let flat: Vec<usize> = flat.device.iter().map(|&d| there[d]).collect();
                assert_eq!(m.device_dependent, Some(flat != m.device), "model {i}, {n} devices without {missing:?}");
                assert_eq!(m.device_dependent, Some(false));
            }
        }
    }
}
