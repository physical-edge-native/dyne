//! The device map, `resource.yaml` and the device graph (issue #561; requirements REQ-MAP-1, REQ-MAP-7 and
//! REQ-MAP-8 of the maintainer's instructions of 2026-12-27).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_graph::{DeviceGraph, Transfer};
use dyne_split::device_map::{decimal, DeviceClass, DeviceMap, DeviceMapInput, Location, NetworkKind, Numeric, Signed};
use dyne_split::error::{ErrorCode, Json};
use dyne_split::rational::Rational;
use dyne_split::resource::{class_defaults, device_yaml_to_resource_yaml, network_defaults, Resource};
use dyne_split::sha256::sha256_hex;

fn r(s: &str) -> Rational {
    Rational::parse(s).unwrap()
}

/// A hall with three sensor boards and a gateway on one radio network, and a server in the cloud behind a cable.
const HALL: &str = "\
version: 1

networks:
  - id: hall-radio
    kind: wireless
    bandwidth_bps: 2000000
    strength: 0.75
    latency_s: 0.004
    energy_j_per_bit: 4.0e-8
    devices: [board-0, board-1, board-2, gateway]
  - id: uplink
    kind: wired
    devices: [gateway, server]

devices:
  - id: board-0
    class: mcu
    flops: 30000000
    memory_bytes: 131072
    fpu: false
    numeric: q15.16
    pos: [0.0, -1.5, 1.2]
    zone: hall-a
    sensors: [distance, temperature]
    location: site
  - id: board-1
    class: mcu
  - id: board-2
    class: mcu
    numeric: f32
    fpu: true
  - id: gateway
    class: cpu
  - id: server
    class: gpu
    location: cloud
";

const HALL_RESOURCE: &str = "\
version: 1
revision: 1
networks:
  - id: hall-radio
    kind: wireless
    bandwidth_bps: 2000000
    strength: 0.75
    latency_s: 0.004
    energy_j_per_bit: 0.00000004
    devices: [board-0, board-1, board-2, gateway]
    defaulted: []
    observed_strength: null
    effective_bps: 1500000
  - id: uplink
    kind: wired
    bandwidth_bps: 100000000
    strength: 1
    latency_s: 0.001
    energy_j_per_bit: 0.000000001
    devices: [gateway, server]
    defaulted: [bandwidth_bps, strength, latency_s, energy_j_per_bit]
    observed_strength: null
    effective_bps: 100000000
devices:
  - id: board-0
    class: mcu
    flops: 30000000
    memory_bytes: 131072
    fpu: false
    numeric: q15.16
    pos: [0, -1.5, 1.2]
    zone: hall-a
    sensors: [distance, temperature]
    location: site
    defaulted: []
    observed: {alive: true, last_heartbeat_s: null, pos: null, zone: null}
    networks: [hall-radio]
  - id: board-1
    class: mcu
    flops: 20000000
    memory_bytes: 262144
    fpu: false
    numeric: f64
    pos: null
    zone: null
    sensors: []
    location: site
    defaulted: [flops, memory_bytes, fpu, numeric, sensors, location]
    observed: {alive: true, last_heartbeat_s: null, pos: null, zone: null}
    networks: [hall-radio]
  - id: board-2
    class: mcu
    flops: 20000000
    memory_bytes: 262144
    fpu: true
    numeric: f32
    pos: null
    zone: null
    sensors: []
    location: site
    defaulted: [flops, memory_bytes, sensors, location]
    observed: {alive: true, last_heartbeat_s: null, pos: null, zone: null}
    networks: [hall-radio]
  - id: gateway
    class: cpu
    flops: 10000000000
    memory_bytes: 4294967296
    fpu: true
    numeric: f64
    pos: null
    zone: null
    sensors: []
    location: site
    defaulted: [flops, memory_bytes, fpu, numeric, sensors, location]
    observed: {alive: true, last_heartbeat_s: null, pos: null, zone: null}
    networks: [hall-radio, uplink]
  - id: server
    class: gpu
    flops: 1000000000000
    memory_bytes: 8589934592
    fpu: true
    numeric: f32
    pos: null
    zone: null
    sensors: []
    location: cloud
    defaulted: [flops, memory_bytes, fpu, numeric, sensors]
    observed: {alive: true, last_heartbeat_s: null, pos: null, zone: null}
    networks: [uplink]
direct:
  - {a: board-0, b: board-1, network: hall-radio}
  - {a: board-0, b: board-2, network: hall-radio}
  - {a: board-0, b: gateway, network: hall-radio}
  - {a: board-1, b: board-2, network: hall-radio}
  - {a: board-1, b: gateway, network: hall-radio}
  - {a: board-2, b: gateway, network: hall-radio}
  - {a: gateway, b: server, network: uplink}
bridges: [gateway]
paths:
  - {a: board-0, b: board-1, hops: 1, devices: [board-0, board-1], networks: [hall-radio]}
  - {a: board-0, b: board-2, hops: 1, devices: [board-0, board-2], networks: [hall-radio]}
  - {a: board-0, b: gateway, hops: 1, devices: [board-0, gateway], networks: [hall-radio]}
  - {a: board-0, b: server, hops: 2, devices: [board-0, gateway, server], networks: [hall-radio, uplink]}
  - {a: board-1, b: board-2, hops: 1, devices: [board-1, board-2], networks: [hall-radio]}
  - {a: board-1, b: gateway, hops: 1, devices: [board-1, gateway], networks: [hall-radio]}
  - {a: board-1, b: server, hops: 2, devices: [board-1, gateway, server], networks: [hall-radio, uplink]}
  - {a: board-2, b: gateway, hops: 1, devices: [board-2, gateway], networks: [hall-radio]}
  - {a: board-2, b: server, hops: 2, devices: [board-2, gateway, server], networks: [hall-radio, uplink]}
  - {a: gateway, b: server, hops: 1, devices: [gateway, server], networks: [uplink]}
cloud_paths:
  - {device: board-0, cloud: server, hops: 2, devices: [board-0, gateway, server], networks: [hall-radio, uplink]}
  - {device: board-1, cloud: server, hops: 2, devices: [board-1, gateway, server], networks: [hall-radio, uplink]}
  - {device: board-2, cloud: server, hops: 2, devices: [board-2, gateway, server], networks: [hall-radio, uplink]}
  - {device: gateway, cloud: server, hops: 1, devices: [gateway, server], networks: [uplink]}
";

#[test]
fn a_device_map_is_read_as_written() {
    let map = DeviceMap::parse(HALL).unwrap();
    assert_eq!((map.version, map.networks.len(), map.devices.len()), (1, 2, 5));
    let radio = &map.networks[0];
    assert_eq!((radio.id.as_str(), radio.kind), ("hall-radio", NetworkKind::Wireless));
    assert_eq!(radio.strength, Some(r("3/4")));
    assert_eq!(radio.energy_j_per_bit, Some(r("1/25000000")));
    assert_eq!(map.networks[1].bandwidth_bps, None);
    let b0 = &map.devices[0];
    assert_eq!(b0.class, DeviceClass::Mcu);
    assert_eq!(b0.numeric, Some(Numeric::Fixed { int_bits: 15, frac_bits: 16 }));
    assert_eq!(b0.pos, Some([Signed::ZERO, Signed::parse("-1.5").unwrap(), Signed::parse("1.2").unwrap()]));
    assert_eq!(b0.sensors.as_deref(), Some(&["distance".to_string(), "temperature".to_string()][..]));
    assert_eq!(map.devices[1].flops, None);
    assert_eq!(map.devices[4].location, Some(Location::Cloud));
    // writing the map and reading it back gives the same map
    assert_eq!(DeviceMap::parse(&map.to_yaml()).unwrap(), map);
}

#[test]
fn blanks_are_filled_and_marked_and_the_text_is_canonical() {
    let text = device_yaml_to_resource_yaml(HALL).unwrap();
    assert_eq!(text, HALL_RESOURCE);
    // the defaults in the text are the ones the functions give
    let wired = network_defaults(NetworkKind::Wired);
    assert_eq!((decimal(wired.bandwidth_bps), decimal(wired.latency_s), decimal(wired.energy_j_per_bit)), ("100000000".into(), "0.001".into(), "0.000000001".into()));
    let radio = network_defaults(NetworkKind::Wireless);
    assert_eq!((decimal(radio.bandwidth_bps), decimal(radio.latency_s), decimal(radio.energy_j_per_bit)), ("1000000".into(), "0.005".into(), "0.00000005".into()));
    assert_eq!(radio.strength, Rational::ONE);
    assert_eq!(class_defaults(DeviceClass::Mcu).memory_bytes, 262144);
    // a microcontroller computes in 64-bit floating point unless its map names a fixed-point format
    assert_eq!((class_defaults(DeviceClass::Mcu).numeric, class_defaults(DeviceClass::Mcu).fpu), (Numeric::F64, false));
    assert_eq!(class_defaults(DeviceClass::Cpu).numeric, Numeric::F64);
    assert_eq!(class_defaults(DeviceClass::Gpu).numeric, Numeric::F32);

    // the same device.yaml gives the same bytes, and so does the same content written another way: other order
    // of entries and keys, block lists, comments, other spellings of the same numbers
    let other = "\
# the same hall
devices:
  - {id: server, location: cloud, class: gpu}
  - class: cpu
    id: gateway
  - id: board-2
    fpu: true
    numeric: f32
    class: mcu
  - id: board-1
    class: mcu
  - id: board-0
    class: mcu
    location: site
    sensors:
      - temperature
      - distance
    zone: hall-a
    pos: [0, -1.50, 12e-1]
    numeric: q15.16
    fpu: false
    memory_bytes: 131072
    flops: 3.0e7
networks:
  - id: uplink
    devices: [server, gateway]
    kind: wired
  - id: hall-radio          # the radio
    devices:
    - gateway
    - board-2
    - board-1
    - board-0
    energy_j_per_bit: 0.00000004
    latency_s: 4e-3
    strength: 3/4
    bandwidth_bps: 2e6
    kind: wireless
";
    assert_eq!(device_yaml_to_resource_yaml(other).unwrap(), text);
    assert_eq!(device_yaml_to_resource_yaml(HALL).unwrap(), text);

    let res = Resource::from_device_map(&DeviceMap::parse(HALL).unwrap()).unwrap();
    assert_eq!(res.sha256(), sha256_hex(text.as_bytes()));
    assert_eq!(res.sha256().len(), 64);
    // read back: the same resource, the same bytes
    let back = Resource::parse(&text).unwrap();
    assert_eq!(back, res);
    assert_eq!(back.to_yaml(), text);
    // a changed derived fact or a changed layout is not the canonical text
    for edited in [text.replace("effective_bps: 1500000", "effective_bps: 1600000"), text.replace("hops: 2", "hops: 1"), text.replace("bridges: [gateway]", "bridges:  [gateway]")] {
        assert_ne!(edited, text);
        assert_eq!(Resource::parse(&edited).unwrap_err().code, ErrorCode::BadInput);
    }
    // a changed input changes the hash
    let weaker = HALL.replace("strength: 0.75", "strength: 0.5");
    assert_ne!(sha256_hex(device_yaml_to_resource_yaml(&weaker).unwrap().as_bytes()), res.sha256());
}

#[test]
fn without_a_device_map_nothing_is_split_and_a_number_of_devices_only_generates_one() {
    let e = DeviceMapInput::resolve(None, None).unwrap_err();
    assert_eq!(e.code, ErrorCode::NoDeviceMap);
    assert!(e.to_json().starts_with("{\"code\":\"E_NO_DEVICE_MAP\",\"message\":\""));
    assert!(e.to_json().ends_with("\"details\":{}}"));

    let input = DeviceMapInput::resolve(None, Some(3)).unwrap();
    assert_eq!(input.generated_from_nodes, Some(3));
    assert_eq!(
        input.yaml,
        "version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [node0, node1, node2]\ndevices:\n  - id: node0\n    class: cpu\n  - id: node1\n    class: cpu\n  - id: node2\n    class: cpu\n"
    );
    assert_eq!(input.device_yaml_sha256, sha256_hex(input.yaml.as_bytes()));
    // the generated text is a device.yaml like any other: reading it gives the same map and the same resource
    let read = DeviceMapInput::from_yaml(&input.yaml).unwrap();
    assert_eq!(read.map, input.map);
    assert_eq!(read.generated_from_nodes, None);
    let g = Resource::from_device_map(&input.map).unwrap().graph();
    assert_eq!(g.len(), 3);
    assert_eq!(g.networks.len(), 1);
    assert_eq!(g.networks[0].kind, NetworkKind::Wired);
    assert!(g.devices.iter().all(|d| d == &dyne_split::device_graph::GraphDevice { id: d.id.clone(), ..g.devices[0].clone() }));
    assert_eq!(g.direct_pairs().len(), 3);
    assert!(g.bridges().is_empty());
    // the order of the devices is the order of their numbers, also past ten devices
    let twelve = Resource::from_device_map(&DeviceMap::identical(12).unwrap()).unwrap();
    let ids: Vec<&str> = twelve.devices.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["node0", "node1", "node2", "node3", "node4", "node5", "node6", "node7", "node8", "node9", "node10", "node11"]);
    assert_eq!(Resource::parse(&twelve.to_yaml()).unwrap(), twelve);
    // the same map written by hand, in another order, is the same resource
    let by_hand = "devices:\n  - {id: node10, class: cpu}\n  - {id: node2, class: cpu}\n  - {id: node1, class: cpu}\nnetworks:\n  - {id: lan, kind: wired, devices: [node10, node1, node2]}\n";
    let r = Resource::from_device_map(&DeviceMap::parse(by_hand).unwrap()).unwrap();
    assert_eq!(r.devices.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(), ["node1", "node2", "node10"]);
    assert_eq!(r.networks[0].devices, ["node1", "node2", "node10"]);
    use dyne_split::device_map::id_order;
    use std::cmp::Ordering::{Equal, Greater, Less};
    for (a, b, want) in [("a2", "a10", Less), ("a10", "a9", Greater), ("a", "a0", Less), ("a01", "a1", Less), ("x9y2", "x9y10", Less), ("b", "a10", Greater), ("m-3", "m-3", Equal), ("7", "a", Less), ("a007b", "a7c", Less)] {
        assert_eq!(id_order(a, b), want, "{a} {b}");
        assert_eq!(id_order(b, a), want.reverse(), "{b} {a}");
    }

    assert_eq!(DeviceMapInput::resolve(None, Some(0)).unwrap_err().code, ErrorCode::BadInput);
    // both given: the device map is used, and the number must agree with it
    assert_eq!(DeviceMapInput::resolve(Some(HALL), Some(5)).unwrap().generated_from_nodes, None);
    assert_eq!(DeviceMapInput::resolve(Some(HALL), Some(4)).unwrap_err().code, ErrorCode::BadInput);
}

#[test]
fn the_graph_answers_what_the_matcher_asks() {
    let g = Resource::from_device_map(&DeviceMap::parse(HALL).unwrap()).unwrap().graph();
    let d = |id: &str| g.device(id).unwrap();
    let (b0, b1, gw, server) = (d("board-0"), d("board-1"), d("gateway"), d("server"));
    let (radio, uplink) = (g.network("hall-radio").unwrap(), g.network("uplink").unwrap());
    assert_eq!(g.networks[radio].effective_bps, r("1500000"));
    assert_eq!(g.direct(b0, b1), Some(radio));
    assert_eq!(g.direct(b0, server), None);
    assert_eq!(g.direct(b0, b0), None);
    assert_eq!(g.bridges(), vec![gw]);
    assert_eq!(g.hops(b0, b0), Some(0));
    assert_eq!(g.hops(b0, b1), Some(1));
    let route = g.route(b0, server).unwrap();
    assert_eq!((route.devices.clone(), route.networks.clone()), (vec![b0, gw, server], vec![radio, uplink]));
    // the way back is the same way
    let back = g.route(server, b0).unwrap();
    assert_eq!((back.devices.clone(), back.networks.clone()), (vec![server, gw, b0], vec![uplink, radio]));
    // 1500 bytes: 12000 bits / 1.5 Mbit/s + 12000 bits / 100 Mbit/s
    assert_eq!(g.transfer_s(b0, server, 1500), Some(r("0.008").checked_add(r("0.00012")).unwrap()));
    assert_eq!(g.latency_s(b0, server), Some(r("0.005")));
    assert_eq!(g.energy_j_per_bit(b0, server), Some(r("4.1e-8")));
    assert_eq!(g.transfer_s(b0, b0, 1500), Some(Rational::ZERO));
    assert_eq!(g.cloud_of(b0), Some(server));
    assert_eq!(g.cloud_route(gw).unwrap().hops(), 1);
    assert_eq!(g.cloud_of(server), None);
    assert_eq!(g.components(), vec![vec![b0, b1, d("board-2"), gw, server]]);
    g.require_connected(&[b0, b1, server]).unwrap();
    assert_eq!(g.devices[b0].sensors, ["distance", "temperature"]);
    assert_eq!(g.devices[server].location, Location::Cloud);

    // the same devices in the crate's first cost model
    let old = g.to_devices();
    assert_eq!(old.devices.len(), 5);
    assert_eq!(old.links.len(), 7);
    assert_eq!(old.devices[b0].ops_per_s, 3.0e7);
    assert_eq!(old.devices[b0].memory, 131072);
    assert!(old.devices[server].central && !old.devices[gw].central);
    let l = old.links[old.link(b0, b1).unwrap()];
    assert_eq!((l.bytes_per_s, l.latency_s, l.joules_per_bit, l.loss), (187500.0, 0.004, 4.0e-8, 0.0));
    assert_eq!(old.link(b0, server), None);
}

/// Two rooms, each with its own radio network and three boards; one board of each room is also on a thin radio
/// link between the rooms.
fn two_rooms(thin_bps: u64) -> String {
    format!(
        "\
networks:
  - {{id: room-a, kind: wireless, bandwidth_bps: 1000000, devices: [a0, a1, a2]}}
  - {{id: room-b, kind: wireless, bandwidth_bps: 1000000, devices: [b0, b1, b2]}}
  - {{id: thin, kind: wireless, bandwidth_bps: {thin_bps}, latency_s: 0.02, devices: [a2, b0]}}
devices:
  - {{id: a0, class: mcu}}
  - {{id: a1, class: mcu}}
  - {{id: a2, class: mcu}}
  - {{id: b0, class: mcu}}
  - {{id: b1, class: mcu}}
  - {{id: b2, class: mcu}}
"
    )
}

#[test]
fn two_groups_joined_by_one_thin_network() {
    let g = Resource::from_device_map(&DeviceMap::parse(&two_rooms(50_000)).unwrap()).unwrap().graph();
    let d = |id: &str| g.device(id).unwrap();
    let n = |id: &str| g.network(id).unwrap();
    // nothing between the rooms is direct except the two bridging boards
    assert_eq!(g.bridges(), vec![d("a2"), d("b0")]);
    assert_eq!(g.direct(d("a0"), d("b1")), None);
    assert_eq!(g.direct(d("a2"), d("b0")), Some(n("thin")));
    let route = g.route(d("a0"), d("b2")).unwrap();
    assert_eq!(route.devices, vec![d("a0"), d("a2"), d("b0"), d("b2")]);
    assert_eq!(route.networks, vec![n("room-a"), n("thin"), n("room-b")]);
    assert_eq!(g.hops(d("a0"), d("b2")), Some(3));
    // a message between the rooms is not treated as direct: its time and delay add up over the three networks
    assert_eq!(g.transfer_s(d("a0"), d("b2"), 125), Some(r("0.001").checked_add(r("0.02")).unwrap().checked_add(r("0.001")).unwrap()));
    assert_eq!(g.latency_s(d("a0"), d("b2")), Some(r("0.03")));

    // radio networks are shared: everything that crosses one adds up against its bandwidth
    let flow = |interface: u64, from: &str, to: &str, bps: u64| Transfer { interface, from: d(from), to: d(to), bits_per_s: Rational::from_int(bps) };
    let flows = [flow(0, "a0", "b2", 20_000), flow(0, "b2", "a0", 0), flow(1, "b1", "a1", 20_000), flow(2, "a0", "a1", 300_000)];
    let loads = g.require_bandwidth(&flows).unwrap();
    assert_eq!(loads[n("thin")].load_bps, r("40000"));
    assert_eq!(loads[n("thin")].binding_bps, r("40000"));
    assert_eq!(loads[n("thin")].capacity_bps, r("50000"));
    assert_eq!(loads[n("room-a")].load_bps, r("340000"));
    assert_eq!(loads[n("room-b")].load_bps, r("40000"));
    // one more flow over the thin network and it is too much
    let mut more = flows.to_vec();
    more.push(flow(7, "a2", "b0", 10_001));
    let e = g.require_bandwidth(&more).unwrap_err();
    assert_eq!(e.code, ErrorCode::InfeasibleBandwidth);
    assert_eq!(
        e.details.to_json(),
        "{\"interface\":0,\"interfaces\":[0,1,7],\"network\":\"thin\",\"network_bps\":50000,\"required_bps\":50001}"
    );
    // the same flows in another order give the same loads
    more.reverse();
    assert_eq!(g.loads(&more).unwrap(), g.loads(&{ let mut m = more.clone(); m.reverse(); m }).unwrap());

    // a cable instead of the thin radio link is used per pair: two pairs each have its bandwidth
    let wired = two_rooms(50_000).replace("{id: thin, kind: wireless,", "{id: thin, kind: wired,").replace("devices: [a2, b0]}", "devices: [a1, a2, b0]}");
    let g = Resource::from_device_map(&DeviceMap::parse(&wired).unwrap()).unwrap().graph();
    let (d, n) = (|id: &str| g.device(id).unwrap(), |id: &str| g.network(id).unwrap());
    let flows = [
        Transfer { interface: 0, from: d("a2"), to: d("b0"), bits_per_s: r("40000") },
        Transfer { interface: 0, from: d("b0"), to: d("a2"), bits_per_s: r("5000") },
        Transfer { interface: 1, from: d("a1"), to: d("b0"), bits_per_s: r("30000") },
    ];
    let loads = g.require_bandwidth(&flows).unwrap();
    assert_eq!((loads[n("thin")].load_bps, loads[n("thin")].binding_bps), (r("75000"), r("45000")));
}

#[test]
fn the_recorded_path_is_the_one_with_the_shortest_transfer_time() {
    // two boards share a slow radio network and each also has a cable to a switch box: the path goes around
    let text = "\
networks:
  - {id: slow, kind: wireless, bandwidth_bps: 10000, devices: [p, q]}
  - {id: cable-p, kind: wired, devices: [p, box]}
  - {id: cable-q, kind: wired, devices: [q, box]}
devices:
  - {id: p, class: cpu}
  - {id: q, class: cpu}
  - {id: box, class: cpu}
";
    let res = Resource::from_device_map(&DeviceMap::parse(text).unwrap()).unwrap();
    let g = res.graph();
    let (p, q, b) = (g.device("p").unwrap(), g.device("q").unwrap(), g.device("box").unwrap());
    assert_eq!(g.direct(p, q), g.network("slow"));
    assert_eq!(g.route(p, q).unwrap().devices, vec![p, b, q]);
    assert!(res.to_yaml().contains("  - {a: p, b: q, hops: 2, devices: [p, box, q], networks: [cable-p, cable-q]}\n"));

    // equal networks: the tie goes to fewer hops, then to the devices and networks that come first
    let text = "\
networks:
  - {id: n1, kind: wired, devices: [a, m1, m2]}
  - {id: n2, kind: wired, devices: [z, m1, m2]}
  - {id: n3, kind: wired, devices: [z, m1, m2]}
devices:
  - {id: a, class: cpu}
  - {id: m1, class: cpu}
  - {id: m2, class: cpu}
  - {id: z, class: cpu}
";
    let g = Resource::from_device_map(&DeviceMap::parse(text).unwrap()).unwrap().graph();
    let (a, m1, z) = (g.device("a").unwrap(), g.device("m1").unwrap(), g.device("z").unwrap());
    let route = g.route(a, z).unwrap();
    assert_eq!((route.devices.clone(), route.networks.clone()), (vec![a, m1, z], vec![g.network("n1").unwrap(), g.network("n2").unwrap()]));
    assert_eq!(g.direct(m1, z), g.network("n2"));
    // building the graph again gives the same graph
    assert_eq!(g, Resource::from_device_map(&DeviceMap::parse(text).unwrap()).unwrap().graph());
}

#[test]
fn devices_that_cannot_reach_each_other_are_reported() {
    let text = "\
networks:
  - {id: left, kind: wired, devices: [a, b]}
  - {id: dead, kind: wireless, strength: 0, devices: [b, c]}
devices:
  - {id: a, class: cpu}
  - {id: b, class: cpu}
  - {id: c, class: cpu}
  - {id: d, class: cpu}
";
    let res = Resource::from_device_map(&DeviceMap::parse(text).unwrap()).unwrap();
    let g = res.graph();
    // a network of strength 0 carries nothing
    assert_eq!(g.direct(1, 2), None);
    assert_eq!(g.components(), vec![vec![0, 1], vec![2], vec![3]]);
    assert_eq!(g.route(0, 2), None);
    assert_eq!(g.transfer_s(0, 2, 1), None);
    g.require_connected(&[0, 1]).unwrap();
    let e = g.require_connected(&[1, 0, 3]).unwrap_err();
    assert_eq!(e.code, ErrorCode::TopologyDisconnected);
    assert_eq!(e.details.to_json(), "{\"components\":[[\"a\",\"b\"],[\"c\"],[\"d\"]]}");
    assert_eq!(g.loads(&[Transfer { interface: 0, from: 0, to: 3, bits_per_s: Rational::ONE }]).unwrap_err().code, ErrorCode::TopologyDisconnected);
    assert!(res.to_yaml().contains("  - {a: a, b: c, hops: null, devices: [], networks: []}\n"));
    assert!(res.to_yaml().contains("  - {device: a, cloud: null, hops: null, devices: [], networks: []}\n"));
    assert_eq!(Resource::parse(&res.to_yaml()).unwrap(), res);
}

#[test]
fn observed_changes_go_into_the_resource_and_raise_the_revision() {
    let mut res = Resource::from_device_map(&DeviceMap::parse(HALL).unwrap()).unwrap();
    let first = res.sha256();
    // a heartbeat alone is recorded without a new revision
    res.heartbeat("gateway", r("12.5")).unwrap();
    assert_eq!(res.revision, 1);
    assert!(res.to_yaml().contains("observed: {alive: true, last_heartbeat_s: 12.5, pos: null, zone: null}"));

    // the gateway stops answering: the boards lose their way to the cloud
    assert!(res.set_alive("gateway", false).unwrap());
    assert!(!res.set_alive("gateway", false).unwrap());
    assert_eq!(res.revision, 2);
    let g = res.graph();
    let (b0, gw, server) = (g.device("board-0").unwrap(), g.device("gateway").unwrap(), g.device("server").unwrap());
    assert!(!g.devices[gw].alive);
    assert_eq!(g.route(b0, server), None);
    assert_eq!(g.cloud_of(b0), None);
    assert_eq!(g.direct(b0, gw), None);
    assert_eq!(g.components().len(), 2);
    assert_ne!(res.sha256(), first);
    assert_eq!(Resource::parse(&res.to_yaml()).unwrap(), res);

    // it comes back
    assert!(res.set_alive("gateway", true).unwrap());
    assert_eq!(res.revision, 3);
    assert_eq!(res.graph().cloud_of(b0), Some(server));

    // the radio gets weaker: the stated strength stays, the effective bandwidth follows the observed one
    assert!(res.set_observed_strength("hall-radio", r("0.5")).unwrap());
    assert_eq!(res.revision, 4);
    assert_eq!(res.graph().networks[0].effective_bps, r("1000000"));
    assert_eq!(res.networks[0].strength, r("0.75"));
    assert_eq!(res.set_observed_strength("hall-radio", r("1.5")).unwrap_err().code, ErrorCode::BadInput);
    assert_eq!(res.revision, 4);

    // a board is seen elsewhere
    let pos = [Signed::parse("2").unwrap(), Signed::parse("-0.5").unwrap(), Signed::ZERO];
    assert!(res.set_observed_position("board-0", Some(pos), Some("hall-b".into())).unwrap());
    assert_eq!(res.revision, 5);
    let g = res.graph();
    assert_eq!((g.devices[b0].pos, g.devices[b0].zone.as_deref()), (Some(pos), Some("hall-b")));
    assert_eq!(res.devices[0].zone.as_deref(), Some("hall-a"));
    assert_eq!(Resource::parse(&res.to_yaml()).unwrap(), res);
    assert_eq!(res.set_alive("nobody", false).unwrap_err().code, ErrorCode::BadInput);
}

#[test]
fn a_wrong_device_map_is_refused_with_the_place_and_the_reason() {
    let cases: [(&str, &str, &str); 16] = [
        ("", "", "empty"),
        ("devices: []\n", "devices", "at least one"),
        ("version: 2\ndevices:\n  - {id: a, class: cpu}\n", "version", "not supported"),
        ("devices:\n  - {id: a}\n", "devices[0].class", "required"),
        ("devices:\n  - {class: cpu}\n", "devices[0].id", "required"),
        ("devices:\n  - {id: a, class: fpga}\n", "devices[0].class", "`gpu`, `cpu` or `mcu`"),
        ("devices:\n  - {id: a, class: cpu}\n  - {id: a, class: mcu}\n", "devices[1].id", "twice"),
        ("devices:\n  - {id: a, class: cpu, flops: fast}\n", "devices[0].flops", "number"),
        ("devices:\n  - {id: a, class: cpu, flops: -5}\n", "devices[0].flops", "number"),
        ("devices:\n  - {id: a, class: cpu, memory_bytes: 1.5}\n", "devices[0].memory_bytes", "whole number"),
        ("devices:\n  - {id: a, class: cpu, colour: red}\n", "devices[0].colour", "unknown key"),
        ("devices:\n  - {id: a, class: cpu, pos: [1, 2]}\n", "devices[0].pos", "three numbers"),
        ("devices:\n  - {id: a, class: cpu, numeric: q40.40}\n", "devices[0].numeric", "fixed-point"),
        ("devices:\n  - {id: a, class: cpu}\nnetworks:\n  - {id: n, kind: wired, devices: [a, b]}\n", "networks[0].devices[1]", "not a declared device"),
        ("devices:\n  - {id: a, class: cpu}\nnetworks:\n  - {id: n, kind: wireless, strength: 1.2, devices: [a]}\n", "networks[0].strength", "between 0 and 1"),
        ("devices:\n  - {id: a, class: cpu}\nnetworks:\n  - {id: n, kind: optical, devices: [a]}\n", "networks[0].kind", "`wireless` or `wired`"),
    ];
    for (text, place, reason) in cases {
        let e = DeviceMap::parse(text).expect_err(text);
        assert_eq!(e.code, ErrorCode::BadInput, "{text}");
        let (Some(Json::Str(location)), Some(Json::Str(why))) = (e.details.get("location"), e.details.get("reason")) else {
            panic!("{text}: {e}");
        };
        // the location is the place, followed by the line where it is known
        let at = if place.is_empty() { "the device map" } else { place };
        assert!(location == at || location.starts_with(&format!("{at} (line ")), "{text}: {e}");
        assert!(why.contains(reason), "{text}: {e}");
    }
    // a text that is not YAML Dyne reads: the line is named
    let e = DeviceMap::parse("devices:\n  - id: a\n\tclass: cpu\n").unwrap_err();
    assert_eq!(
        e.to_json(),
        "{\"code\":\"E_BAD_INPUT\",\"message\":\"bad input at line 3: a tab in the indentation (use spaces)\",\"details\":{\"location\":\"line 3\",\"reason\":\"a tab in the indentation (use spaces)\"}}"
    );
    // a single device and no network is a device map
    let g: DeviceGraph = Resource::from_device_map(&DeviceMap::parse("devices:\n  - {id: only, class: cpu}\n").unwrap()).unwrap().graph();
    assert_eq!((g.len(), g.networks.len(), g.hops(0, 0)), (1, 0, Some(0)));
}

#[test]
fn the_command_writes_the_file_or_nothing() {
    let dir = std::env::temp_dir().join(format!("dyne-resource-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, out) = (dir.join("device.yaml"), dir.join("resource.yaml"));
    std::fs::write(&input, HALL).unwrap();
    let bin = env!("CARGO_BIN_EXE_dyne-resource");
    let run = |args: &[&std::ffi::OsStr]| std::process::Command::new(bin).args(args).output().unwrap();
    let o = run(&[input.as_os_str(), "-o".as_ref(), out.as_os_str()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    // the bytes of the file are the bytes the library gives; nothing else is left in the folder
    assert_eq!(std::fs::read_to_string(&out).unwrap(), HALL_RESOURCE);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);

    // a wrong device map: structured error, non-zero status, no file
    std::fs::remove_file(&out).unwrap();
    std::fs::write(&input, HALL.replace("class: gpu", "class: abacus")).unwrap();
    let o = run(&[input.as_os_str(), "-o".as_ref(), out.as_os_str()]);
    assert_eq!(o.status.code(), Some(1));
    let err = String::from_utf8(o.stderr).unwrap();
    assert!(err.starts_with("{\"code\":\"E_BAD_INPUT\",\"message\":\"bad input at devices[4].class (line "), "{err}");
    assert!(err.trim_end().ends_with("}}") && err.trim_end().lines().count() == 1, "{err}");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

    // no device map at all
    let o = run(&["-o".as_ref(), out.as_os_str()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8(o.stderr).unwrap().starts_with("{\"code\":\"E_NO_DEVICE_MAP\""));
    assert!(!out.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A site of the size the instructions name: more than a hundred boards on several radio networks, robots that
/// bring their own boards, and a server in the cloud.
#[test]
fn a_large_site_is_handled_and_stays_canonical() {
    let mut devices = String::from("devices:\n  - {id: cloud, class: gpu, location: cloud}\n  - {id: gateway, class: cpu}\n");
    let mut networks = String::from("networks:\n  - {id: uplink, kind: wired, devices: [gateway, cloud]}\n");
    let mut backbone = vec!["gateway".to_string()];
    for room in 0..6 {
        let mut ids = Vec::new();
        for i in 0..20 {
            let id = format!("r{room}-b{i:02}");
            devices += &format!("  - {{id: {id}, class: mcu, zone: room-{room}, sensors: [temperature]}}\n");
            ids.push(id);
        }
        backbone.push(ids[0].clone());
        networks += &format!("  - {{id: room-{room}, kind: wireless, strength: 0.{}, devices: [{}]}}\n", 5 + room % 4, ids.join(", "));
    }
    networks += &format!("  - {{id: backbone, kind: wireless, bandwidth_bps: 250000, devices: [{}]}}\n", backbone.join(", "));
    for robot in 0..2 {
        let ids: Vec<String> = (0..8).map(|i| format!("robot{robot}-j{i}")).collect();
        for id in &ids {
            devices += &format!("  - {{id: {id}, class: mcu, location: robot}}\n");
        }
        networks += &format!("  - {{id: robot{robot}-bus, kind: wired, devices: [{}]}}\n", ids.join(", "));
        networks += &format!("  - {{id: robot{robot}-radio, kind: wireless, devices: [{}, r{robot}-b00]}}\n", ids[0]);
    }
    let text = format!("{networks}{devices}");
    let res = Resource::from_device_map(&DeviceMap::parse(&text).unwrap()).unwrap();
    let g = res.graph();
    assert_eq!(g.len(), 138);
    assert_eq!(g.components().len(), 1);
    // every device that is not in the cloud has a way there, and it ends at the cloud device
    let cloud = g.device("cloud").unwrap();
    for a in (0..g.len()).filter(|&a| a != cloud) {
        let route = g.cloud_route(a).unwrap();
        assert_eq!((route.devices[0], *route.devices.last().unwrap()), (a, cloud));
        assert_eq!(route.devices.len(), route.networks.len() + 1);
        // consecutive devices of a path are on the network between them
        for (h, &k) in route.networks.iter().enumerate() {
            assert!(g.networks[k].devices.contains(&route.devices[h]) && g.networks[k].devices.contains(&route.devices[h + 1]));
        }
    }
    // a joint of a robot reaches a board of the farthest room over four networks: the robot's bus, its radio
    // link, the backbone between the rooms, and the room's own network
    let (j, b) = (g.device("robot1-j7").unwrap(), g.device("r5-b19").unwrap());
    let names: Vec<&str> = g.route(j, b).unwrap().networks.iter().map(|&k| g.networks[k].id.as_str()).collect();
    assert_eq!(names, ["robot1-bus", "robot1-radio", "backbone", "room-5"]);
    assert_eq!(g.hops(j, b), Some(4));
    // the text is the same from a second run, and reading it back gives the same resource
    let yaml = res.to_yaml();
    assert_eq!(Resource::from_device_map(&DeviceMap::parse(&text).unwrap()).unwrap().to_yaml(), yaml);
    assert_eq!(Resource::parse(&yaml).unwrap(), res);
}

#[test]
fn a_tool_with_its_own_number_of_devices_checks_it_against_the_map() {
    // --nodes 3 alone: the shorthand
    let generated = DeviceMapInput::for_count(None, None, Some(3)).unwrap();
    assert_eq!(generated.generated_from_nodes, Some(3));
    // --devices 3 alone, and --devices 3 with --nodes 3: the same map
    assert_eq!(DeviceMapInput::for_count(Some(3), None, None).unwrap(), generated);
    assert_eq!(DeviceMapInput::for_count(Some(3), None, Some(3)).unwrap(), generated);
    assert_eq!(DeviceMapInput::for_count(Some(3), None, Some(4)).unwrap_err().code, ErrorCode::BadInput);
    // a written device map: its number of devices must be the tool's
    assert_eq!(DeviceMapInput::for_count(None, Some(HALL), None).unwrap().map.devices.len(), 5);
    assert_eq!(DeviceMapInput::for_count(None, Some(HALL), Some(5)).unwrap().generated_from_nodes, None);
    assert_eq!(DeviceMapInput::for_count(None, Some(HALL), Some(4)).unwrap_err().code, ErrorCode::BadInput);
    // nothing at all
    assert_eq!(DeviceMapInput::for_count(None, None, None).unwrap_err().code, ErrorCode::NoDeviceMap);
}

#[test]
fn networks_differ_and_the_sharing_model_is_a_setting() {
    use dyne_split::device_graph::{Share, Sharing};
    // three networks that differ in every figure: a strong cable, a weak radio link, a slow serial line
    let text = "\
networks:
  - {id: cable, kind: wired, bandwidth_bps: 50000000, strength: 1, latency_s: 0.0005, energy_j_per_bit: 2e-9, devices: [hub, pc]}
  - {id: radio, kind: wireless, bandwidth_bps: 4000000, strength: 0.25, latency_s: 0.006, energy_j_per_bit: 6e-8, devices: [hub, s0, s1]}
  - {id: serial, kind: wired, bandwidth_bps: 115200, latency_s: 0.002, energy_j_per_bit: 1e-8, devices: [s1, tail]}
devices:
  - {id: hub, class: cpu, pos: [0, 0, 1]}
  - {id: pc, class: cpu, pos: [4, 0, 1], sensors: [camera]}
  - {id: s0, class: mcu, pos: [-1, 2, 0.5], sensors: [temperature]}
  - {id: s1, class: mcu, pos: [1, 2, 0.5], sensors: [temperature, distance]}
  - {id: tail, class: mcu}
";
    let res = Resource::from_device_map(&DeviceMap::parse(text).unwrap()).unwrap();
    let g = res.graph();
    let d = |id: &str| g.device(id).unwrap();
    let n = |id: &str| g.network(id).unwrap();
    // each network keeps its own figures; the path pc -> tail adds them up over cable, radio and serial
    assert_eq!(g.networks[n("radio")].effective_bps, r("1000000"));
    let route = g.route(d("pc"), d("tail")).unwrap();
    assert_eq!(route.networks, vec![n("cable"), n("radio"), n("serial")]);
    assert_eq!(route.devices, vec![d("pc"), d("hub"), d("s1"), d("tail")]);
    assert_eq!(g.latency_s(d("pc"), d("tail")), Some(r("0.0085")));
    assert_eq!(g.energy_j_per_bit(d("pc"), d("tail")), Some(r("7.2e-8")));
    // 1440 bytes = 11520 bits: 11520/5e7 + 11520/1e6 + 11520/115200
    let t = r("0.0002304").checked_add(r("0.01152")).unwrap().checked_add(r("0.1")).unwrap();
    assert_eq!(g.transfer_s(d("pc"), d("tail"), 1440), Some(t));

    // the default sharing: the radio is shared, the cables are per pair
    assert_eq!((g.networks[n("radio")].shared, g.networks[n("cable")].shared, g.networks[n("serial")].shared), (true, false, false));
    let transfer = |interface: u64, from: &str, to: &str, bps: u64| Transfer { interface, from: d(from), to: d(to), bits_per_s: Rational::from_int(bps) };
    let flows = [transfer(0, "s0", "hub", 400_000), transfer(1, "s1", "hub", 400_000), transfer(2, "s0", "s1", 300_000)];
    let shared = g.loads(&flows).unwrap();
    assert_eq!((shared[n("radio")].load_bps, shared[n("radio")].binding_bps), (r("1100000"), r("1100000")));
    assert_eq!(g.require_bandwidth(&flows).unwrap_err().code, ErrorCode::InfeasibleBandwidth);

    // the setting: every pair on the radio has its bandwidth to itself; the same flows now fit
    let per_pair = Sharing::parse("wireless=pair").unwrap();
    assert_eq!(per_pair, Sharing { wired: Share::PerPair, wireless: Share::PerPair });
    let gp = res.graph_with(&per_pair);
    assert!(!gp.networks[n("radio")].shared);
    let loads = gp.require_bandwidth(&flows).unwrap();
    assert_eq!((loads[n("radio")].load_bps, loads[n("radio")].binding_bps), (r("1100000"), r("400000")));
    // and the other way: a cable that is one shared medium
    let bus = Sharing::parse("wired=shared, wireless=shared").unwrap();
    let gb = res.graph_with(&bus);
    assert!(gb.networks[n("serial")].shared && gb.networks[n("cable")].shared);
    // the paths do not depend on the sharing model; only who is held against the bandwidth does
    assert_eq!(gb.route(d("pc"), d("tail")), g.route(d("pc"), d("tail")));
    assert_eq!(Sharing::default().canonical(), "wired=pair,wireless=shared");
    assert_eq!(Sharing::parse(&bus.canonical()).unwrap(), bus);
    assert_eq!(Sharing::parse("").unwrap(), Sharing::default());
    for bad in ["wireless", "radio=shared", "wired=half"] {
        assert_eq!(Sharing::parse(bad).unwrap_err().code, ErrorCode::BadInput, "{bad}");
    }
    // the matcher's view of the devices takes the sharing from the graph
    let supply = dyne_split::matching::Supply::from_device_graph(&gp);
    assert!(supply.networks.iter().all(|net| !net.wireless));
    assert!(dyne_split::matching::Supply::from_device_graph(&g).networks[n("radio")].wireless);

    // positions and sensors, for placing units near devices
    assert_eq!(g.position(d("s0")), Some([-1.0, 2.0, 0.5]));
    assert_eq!(g.position(d("tail")), None);
    let point = [Signed::parse("0.5").unwrap(), Signed::parse("2").unwrap(), Signed::parse("0.5").unwrap()];
    assert_eq!(g.distance_squared(d("s0"), point), Some(r("2.25")));
    assert_eq!(g.distance_squared(d("s1"), point), Some(r("0.25")));
    assert_eq!(g.distance_squared(d("hub"), point), Some(r("4.5")));
    assert_eq!(g.distance_squared(d("tail"), point), None);
    assert_eq!(g.with_sensor("temperature"), vec![d("s0"), d("s1")]);
    assert_eq!(g.with_sensor("camera"), vec![d("pc")]);
    assert!(g.with_sensor("pressure").is_empty());
}

/// Two boards with a fast radio network that is costly per bit and a slow, frugal one through a relay.
const FRUGAL: &str = "\
version: 1
networks:
  - {id: fast, kind: wireless, bandwidth_bps: 10000000, energy_j_per_bit: 1.0e-7, devices: [a, b]}
  - {id: slow-1, kind: wireless, bandwidth_bps: 100000, energy_j_per_bit: 1.0e-9, devices: [a, relay]}
  - {id: slow-2, kind: wireless, bandwidth_bps: 100000, energy_j_per_bit: 1.0e-9, devices: [relay, b]}
devices:
  - {id: a, class: mcu}
  - {id: b, class: mcu}
  - {id: relay, class: mcu}
";

#[test]
fn the_path_of_least_power_is_recorded_when_asked_for() {
    let resource = Resource::from_device_map(&DeviceMap::parse(FRUGAL).unwrap()).unwrap();
    let g = resource.graph();
    let (a, b, relay) = (g.device("a").unwrap(), g.device("b").unwrap(), g.device("relay").unwrap());
    // by time the direct network, by power the two frugal ones through the relay
    assert_eq!(g.route(a, b).unwrap().devices, vec![a, b]);
    let frugal = g.power_route(a, b).unwrap();
    assert_eq!(frugal.devices, vec![a, relay, b]);
    assert_eq!(g.power_route(b, a).unwrap().devices, vec![b, relay, a]);
    assert_eq!(g.route_energy_j_per_bit(frugal), Some(r("2e-9")));
    assert_eq!(g.route_energy_j_per_bit(g.route(a, b).unwrap()), Some(r("1e-7")));
    assert_eq!(g.route_energy_j_per_bit(g.route(a, b).unwrap()), g.energy_j_per_bit(a, b));
    // what the frugal path costs in time is there to weigh against it
    assert_eq!(g.route_transfer_s(frugal, 1000), Some(r("0.16")));
    assert_eq!(g.route_transfer_s(g.route(a, b).unwrap(), 1000), g.transfer_s(a, b, 1000));
    assert!(g.route_latency_s(frugal).unwrap() > g.latency_s(a, b).unwrap());
    // where the two rules agree, the paths are the same
    assert_eq!(g.power_route(a, relay), g.route(a, relay));
    assert_eq!(g.power_route(a, a).unwrap().hops(), 0);

    // the file has the section only when asked for; nothing else changes, and both forms read back
    let plain = resource.to_yaml();
    assert!(!plain.contains("power_paths"));
    let with = resource.clone().with_power_paths(true);
    let text = with.to_yaml();
    assert!(text.starts_with(&plain));
    assert_eq!(&text[plain.len()..], "power_paths:\n  - {a: a, b: b, hops: 2, devices: [a, relay, b], networks: [slow-1, slow-2]}\n  - {a: a, b: relay, hops: 1, devices: [a, relay], networks: [slow-1]}\n  - {a: b, b: relay, hops: 1, devices: [b, relay], networks: [slow-2]}\n");
    assert_eq!(Resource::parse(&text).unwrap(), with);
    assert_eq!(Resource::parse(&plain).unwrap(), resource);
    assert_eq!(with.revision, resource.revision);
    // a device that went silent is on no path of either kind
    let mut down = with.clone();
    down.set_alive("relay", false).unwrap();
    let g = down.graph();
    assert_eq!(g.power_route(a, b).unwrap().devices, vec![a, b]);
    assert_eq!(g.power_route(a, relay), None);
    assert!(down.to_yaml().ends_with("  - {a: a, b: relay, hops: null, devices: [], networks: []}\n  - {a: b, b: relay, hops: null, devices: [], networks: []}\n"));
}

#[test]
fn a_changed_device_map_is_taken_into_the_running_resource() {
    let mut resource = Resource::from_device_map(&DeviceMap::parse(FRUGAL).unwrap()).unwrap();
    resource.set_alive("relay", false).unwrap();
    resource.heartbeat("a", r("12.5")).unwrap();
    resource.set_observed_strength("fast", r("0.5")).unwrap();
    assert_eq!(resource.revision, 3);

    // the same declarations, written differently: nothing changes
    let same = FRUGAL.replace("version: 1\n", "version: 1\n# checked on site\n");
    let before = resource.clone();
    assert!(!resource.refresh_from_yaml(&same).unwrap());
    assert_eq!(resource, before);

    // a device joins and one item of another changes: the numbering continues and what was observed stays
    let grown = FRUGAL.replace("  - {id: b, class: mcu}\n", "  - {id: b, class: mcu, memory_bytes: 524288}\n  - {id: c, class: cpu}\n").replace("devices: [a, b]}", "devices: [a, b, c]}");
    assert!(resource.refresh_from_yaml(&grown).unwrap());
    assert_eq!(resource.revision, 4);
    let device = |res: &Resource, id: &str| res.devices.iter().find(|d| d.id == id).unwrap().clone();
    assert!(!device(&resource, "relay").observed.alive);
    assert_eq!(device(&resource, "a").observed.last_heartbeat_s, Some(r("12.5")));
    assert_eq!(resource.networks.iter().find(|n| n.id == "fast").unwrap().observed_strength, Some(r("0.5")));
    assert_eq!(device(&resource, "b").memory_bytes, 524288);
    assert!(device(&resource, "c").observed.alive);
    assert_eq!(device(&resource, "c").observed.last_heartbeat_s, None);
    // the derived part is that of the new map in its observed state: made afresh from the same file and brought
    // to the same observed state, the text differs only in the revision
    let mut fresh = Resource::from_device_map(&DeviceMap::parse(&grown).unwrap()).unwrap();
    fresh.set_alive("relay", false).unwrap();
    fresh.heartbeat("a", r("12.5")).unwrap();
    fresh.set_observed_strength("fast", r("0.5")).unwrap();
    assert_eq!(resource.to_yaml().replace("revision: 4\n", "revision: 3\n"), fresh.to_yaml());
    assert_eq!(Resource::parse(&resource.to_yaml()).unwrap(), resource);

    // a device is taken out of the file: it is gone from the resource, with its networks' lists
    let shrunk = grown.replace("  - {id: relay, class: mcu}\n", "").replace("devices: [a, relay]}", "devices: [a]}").replace("devices: [relay, b]}", "devices: [b]}");
    assert!(resource.refresh_from_yaml(&shrunk).unwrap());
    assert_eq!(resource.revision, 5);
    assert!(resource.devices.iter().all(|d| d.id != "relay"));
    // a file that is wrong changes nothing and says where
    let before = resource.clone();
    let e = resource.refresh_from_yaml(&shrunk.replace("class: cpu", "class: mainframe")).unwrap_err();
    assert_eq!(e.code, ErrorCode::BadInput);
    assert_eq!(resource, before);

    // polled as a file: only a change of content is taken in, the new resource.yaml is written, a broken file
    // leaves both as they were and is looked at again
    let dir = std::env::temp_dir().join(format!("dyne-device-map-poll-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (file, out) = (dir.join("device.yaml"), dir.join("resource.yaml"));
    std::fs::write(&file, FRUGAL).unwrap();
    let mut resource = Resource::from_device_map(&DeviceMap::parse(FRUGAL).unwrap()).unwrap();
    let mut polled = dyne_split::resource::DeviceFile::new(&file, Some(FRUGAL));
    assert!(!polled.poll(&mut resource, Some(&out)).unwrap());
    assert!(!out.exists());
    std::fs::write(&file, &same).unwrap();
    assert!(!polled.poll(&mut resource, Some(&out)).unwrap());
    assert!(!out.exists());
    std::fs::write(&file, "version: 1\nnetworks: [\n").unwrap();
    assert!(polled.poll(&mut resource, Some(&out)).is_err());
    assert!(!out.exists());
    assert_eq!(resource.revision, 1);
    std::fs::write(&file, &grown).unwrap();
    assert!(polled.poll(&mut resource, Some(&out)).unwrap());
    assert_eq!(resource.revision, 2);
    assert_eq!(std::fs::read_to_string(&out).unwrap(), resource.to_yaml());
    assert!(!polled.poll(&mut resource, Some(&out)).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_floating_point_model_keeps_its_data_type_on_every_device() {
    use dyne_split::device_graph::target_numeric;
    let q = Numeric::from_name("q15.16").unwrap();
    assert_eq!(target_numeric(q, Some(Numeric::F32)), Numeric::F32);
    assert_eq!(target_numeric(Numeric::F64, Some(Numeric::F32)), Numeric::F32);
    assert_eq!(target_numeric(Numeric::F32, Some(Numeric::F64)), Numeric::F64);
    // a problem without a data type of its own is computed in the device's format
    assert_eq!(target_numeric(q, None), q);
    assert_eq!(target_numeric(Numeric::F32, None), Numeric::F32);
}

#[test]
fn the_runtimes_a_device_names_and_the_default_by_class() {
    let text = "version: 1\nnetworks:\n  - {id: lan, kind: wired, devices: [board, box, card, old]}\ndevices:\n  - {id: board, class: mcu}\n  - {id: box, class: cpu}\n  - {id: card, class: gpu, runtimes: []}\n  - {id: old, class: mcu, runtimes: [tflite, onnxruntime, tflite]}\n";
    let map = DeviceMap::parse(text).unwrap();
    assert_eq!(DeviceMap::parse(&map.to_yaml()).unwrap(), map);
    let resource = Resource::from_device_map(&map).unwrap();
    let g = resource.graph();
    let runs = |id: &str| g.devices[g.device(id).unwrap()].runs("onnxruntime");
    // nothing named: by class; named: as named, also when that is nothing
    assert_eq!((runs("board"), runs("box"), runs("card"), runs("old")), (false, true, false, true));
    assert_eq!(g.with_runtime("onnxruntime"), vec![g.device("box").unwrap(), g.device("old").unwrap()]);
    assert_eq!(g.with_runtime("tflite"), vec![g.device("old").unwrap()]);
    // the resource file has the item only where the device map gave it, sorted and without repeats
    let yaml = resource.to_yaml();
    assert_eq!(yaml.matches("    runtimes: ").count(), 2);
    assert!(yaml.contains("    runtimes: []\n") && yaml.contains("    runtimes: [onnxruntime, tflite]\n"), "{yaml}");
    assert_eq!(Resource::parse(&yaml).unwrap(), resource);
    // so a device map that does not use the item gives the file it gave before the item existed
    let plain = Resource::from_device_map(&DeviceMap::parse(&text.replace(", runtimes: []", "").replace(", runtimes: [tflite, onnxruntime, tflite]", "")).unwrap()).unwrap();
    assert!(!plain.to_yaml().contains("runtimes"));
    assert_eq!(plain.to_yaml().lines().count() + 2, yaml.lines().count());
    // a device that went silent runs nothing
    let mut down = resource.clone();
    down.set_alive("box", false).unwrap();
    assert_eq!(down.graph().with_runtime("onnxruntime"), vec![g.device("old").unwrap()]);
    // not a list of words
    assert_eq!(DeviceMap::parse(&text.replace("runtimes: []", "runtimes: 3")).unwrap_err().code, ErrorCode::BadInput);
}
