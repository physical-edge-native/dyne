//! Conversion of a model into small models that read their neighbours only, plus one global model
//! (`dyne_split::sn`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::rational::Rational;
use dyne_split::sn::{self, Conditions, Data, Distribution, GlobalSetting, LinearModel, Neighbors, Original, Places, PlanKind, Settings, Target};

/// One explicit step of heat on an `nx × ny` grid with insulated walls: `u_i + r Σ_j (u_j − u_i)`, as a matrix.
fn heat_step(nx: usize, ny: usize, r: f64, format: Format) -> LinearModel {
    let n = nx * ny;
    let mut a = vec![0.0f64; n * n];
    for y in 0..ny {
        for x in 0..nx {
            let i = x + nx * y;
            let mut near = Vec::new();
            if x > 0 {
                near.push(i - 1);
            }
            if x + 1 < nx {
                near.push(i + 1);
            }
            if y > 0 {
                near.push(i - nx);
            }
            if y + 1 < ny {
                near.push(i + nx);
            }
            a[i * n + i] = format.round(1.0 - r * near.len() as f64);
            for j in near {
                a[i * n + j] = format.round(r);
            }
        }
    }
    LinearModel::from_dense(format, n, &a, &vec![0.0; n])
}

/// Four devices in a row: each wired to the next, and to no other.
const ROW: &str = "\
version: 1

networks:
  - id: wire-01
    kind: wired
    devices: [dev-0, dev-1]
  - id: wire-12
    kind: wired
    devices: [dev-1, dev-2]
  - id: wire-23
    kind: wired
    devices: [dev-2, dev-3]

devices:
  - id: dev-0
    class: cpu
  - id: dev-1
    class: cpu
  - id: dev-2
    class: cpu
  - id: dev-3
    class: cpu
";

fn settings() -> Settings {
    Settings { data: Data::generated(11, 64, Distribution::Normal), ..Settings::default() }
}

fn heat_on_four() -> (Original, Places, DeviceMapInput) {
    (Original::Linear(heat_step(8, 4, 0.2, Format::F64)), Places::grid([8, 4, 1], 1.0).unwrap(), DeviceMapInput::from_nodes(4).unwrap())
}

#[test]
fn a_local_linear_model_is_converted_without_training_and_meets_the_four_conditions() {
    let (original, places, devices) = heat_on_four();
    let c = sn::convert(&original, &places, &devices, &settings()).unwrap();
    assert!(c.direct);
    assert_eq!(c.equivalence.steps, 0);
    assert_eq!(c.equivalence.kind, "task_metric");
    assert_eq!(c.equivalence.metric, "one_minus_relative_l2");
    assert!(c.equivalence.value >= 0.99, "{}", c.equivalence.value);
    assert_eq!(c.equivalence.data_sha256.len(), 64);
    assert_eq!(c.kind, PlanKind::StructureNative);
    assert_eq!(c.conditions, Conditions { device_mapping: true, matching: true, neighbor_only: true, global_model: true });
    // one small model per device, and a global model that reads summaries no larger than the limit
    assert_eq!(c.plan.parts.len(), 4);
    let g = c.plan.global.as_ref().expect("a converted model always has a global model");
    assert!(g.summary_dimension >= 1 && g.summary_dimension <= 8);
    assert_eq!(g.links.len(), 4);
    assert!(c.plan.parts.iter().any(|p| p.device == g.device));
    // the plan's interfaces are the neighbouring small models
    let pairs: Vec<(usize, usize)> = c.plan.interfaces.iter().map(|i| (i.a, i.b)).collect();
    assert_eq!(pairs, c.decided.parts.iter().map(|p| (p.a, p.b)).collect::<Vec<_>>());
    assert!(!pairs.is_empty());
    // the conversion without training starts with a correction of zero and reproduces the original
    let x: Vec<f64> = (0..32).map(|i| (i as f64 * 0.37).sin()).collect();
    let run = c.model.run(&x).unwrap();
    assert!(run.corrections.iter().all(|&g| g == 0.0));
    let want = original.eval(&x).unwrap();
    for (a, b) in run.outputs.iter().zip(&want) {
        assert!((a - b).abs() <= 1e-14, "{a} {b}");
    }
    // only neighbours exchanged values
    assert!(run.exchanged.iter().all(|&(a, b, _)| c.decided.are_neighbors(a, b)));
    // the same weights at every place: the walls are missing neighbours, not other weights
    assert!(c.sharing.shared);
    assert_eq!(c.sharing.reason, "same_stencil");
    assert!(c.sharing.weights_sha256.windows(2).all(|w| w[0] == w[1]));
    // the plan reads back as it was written
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&c.plan.to_json()).unwrap(), c.plan);
    // the plan says all of it
    let json = c.plan_json();
    assert!(json.contains("\"kind\":\"structure_native\""));
    assert!(json.contains("\"structure_native\":{\"device_mapping\":true,\"matching\":true,\"neighbor_only\":true,\"global_model\":true}"));
    assert!(json.contains("\"equivalence\":{\"kind\":\"task_metric\",\"metric\":\"one_minus_relative_l2\""));
    for key in ["\"threshold\":\"99/100\"", "\"data_sha256\":", "\"seed\":0", "\"steps\":0", "\"artifact\":\"global.json\""] {
        assert!(json.contains(key), "{key}");
    }
}

#[test]
fn two_conversions_give_the_same_bytes() {
    let (original, places, devices) = heat_on_four();
    let a = sn::convert(&original, &places, &devices, &settings()).unwrap();
    let b = sn::convert(&original, &places, &devices, &settings()).unwrap();
    assert_eq!(a.plan_json(), b.plan_json());
    assert_eq!(a.artifacts, b.artifacts);
    // every part's description is the file the plan names
    for p in &a.plan.parts {
        let path = p.artifact.as_ref().unwrap();
        let text = &a.artifacts.iter().find(|(name, _)| name == path).unwrap().1;
        assert_eq!(p.artifact_sha256.as_deref(), Some(dyne_split::sha256::sha256_hex(text.as_bytes()).as_str()));
    }
}

#[test]
fn a_result_that_misses_a_condition_is_not_called_structure_native() {
    let (original, places, devices) = heat_on_four();
    // no global model
    let c = sn::convert(&original, &places, &devices, &Settings { global: GlobalSetting::Forbid, ..settings() }).unwrap();
    assert_eq!(c.kind, PlanKind::Distributed);
    assert!(!c.conditions.global_model);
    assert!(c.plan.global.is_none());
    assert!(c.plan_json().contains("\"kind\":\"distributed\""));
    assert!(c.plan_json().contains("\"global_model\":false"));
    // parts given by hand, not found by matching
    let by_hand: Vec<usize> = (0..32).map(|i| (i % 8) / 2).collect();
    let c = sn::convert(&original, &places, &devices, &Settings { assignment: Some(by_hand), ..settings() }).unwrap();
    assert_eq!(c.kind, PlanKind::Distributed);
    assert_eq!(c.conditions, Conditions { device_mapping: true, matching: false, neighbor_only: true, global_model: true });
    // the kind follows the conditions and nothing else
    let all = Conditions { device_mapping: true, matching: true, neighbor_only: true, global_model: true };
    assert_eq!(PlanKind::of(&all, true, true), PlanKind::StructureNative);
    for k in 0..4 {
        let mut one_missing = all;
        match k {
            0 => one_missing.device_mapping = false,
            1 => one_missing.matching = false,
            2 => one_missing.neighbor_only = false,
            _ => one_missing.global_model = false,
        }
        assert_ne!(PlanKind::of(&one_missing, true, true), PlanKind::StructureNative);
    }
    assert_eq!(PlanKind::of(&Conditions { global_model: false, ..all }, false, false), PlanKind::ExactPartition);
}

#[test]
fn the_structural_check_follows_what_each_computation_reads() {
    let (original, places, devices) = heat_on_four();
    let c = sn::convert(&original, &places, &devices, &Settings { matcher: Default::default(), ..settings() }).unwrap();
    let pairs: Vec<(usize, usize)> = c.plan.interfaces.iter().map(|i| (i.a, i.b)).collect();
    let good = sn::check::check(&c.model, &pairs, 8);
    assert!(good.neighbor_only(true), "{:?}", good.violations);
    // a place that reads a place of a part that is not a neighbour breaks the first two properties
    let far = (0..4).flat_map(|a| (0..4).map(move |b| (a, b))).find(|&(a, b)| a != b && !c.decided.are_neighbors(a, b));
    if let Some((a, b)) = far {
        let mut model = c.model.clone();
        let (i, j) = (model.places_of(a)[0], model.places_of(b)[0]);
        model.neighbors[i].push(j);
        let bad = sn::check::check(&model, &pairs, 8);
        assert!(!bad.own_and_interfaces_only && !bad.reach_within_rounds);
        assert!(!bad.neighbor_only(true));
        assert!(!bad.violations.is_empty());
    }
    // a summary larger than the limit is not accepted
    assert!(!sn::check::check(&c.model, &pairs, 0).global_reads_summaries_only);
}

#[test]
fn neighbours_need_connected_places_and_devices_that_talk_directly() {
    // 8 places in a ring, 4 devices in a row: the ring's closing edge joins the two ends of the row, which do not
    // talk directly
    let n = 8;
    let edges: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
    let places = Places::from_edges(n, &edges).unwrap();
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = 0.5;
        a[i * n + (i + 1) % n] = 0.25;
        a[i * n + (i + n - 1) % n] = 0.25;
    }
    let original = Original::Linear(LinearModel::from_dense(Format::F64, n, &a, &vec![0.0; n]));
    let devices = DeviceMapInput::from_yaml(ROW).unwrap();
    let assignment: Vec<usize> = (0..n).map(|i| i / 2).collect();
    let s = Settings { assignment: Some(assignment), metric_threshold: Some(Rational::ZERO), hidden: 4, max_steps: 25, ..settings() };
    // the closing edge carries a coefficient, so the Jacobian cannot be cut out whole: the model is trained, and
    // no place reads across the edge that was dropped
    let c = sn::convert(&original, &places, &devices, &s).unwrap();
    assert!(!c.direct);
    assert_eq!(c.equivalence.steps, 25);
    assert!(!c.model.neighbors[0].contains(&7) && !c.model.neighbors[7].contains(&0));
    assert!(c.conditions.neighbor_only && c.conditions.device_mapping && !c.conditions.matching);
    // the rule itself: places 7 and 0 are connected, parts 3 and 0 are not neighbours
    let graph = places.graph(&Neighbors::Coupling).unwrap();
    let ids: Vec<String> = (0..4).map(|k| format!("dev-{k}")).collect();
    let resource = devices.resource().unwrap();
    let d = sn::neighbors::decide(&graph, &(0..n).map(|i| i / 2).collect::<Vec<_>>(), &ids, &resource).unwrap();
    assert_eq!(d.parts.iter().map(|p| (p.a, p.b)).collect::<Vec<_>>(), vec![(0, 1), (1, 2), (2, 3)]);
    assert_eq!(d.dropped, vec![(0, 7)]);
    assert_eq!(d.place[0], vec![1]);
    assert_eq!(d.place[7], vec![6]);
    assert_eq!(d.parts[0].network.as_deref(), Some("wire-01"));
    assert_eq!((d.parts[0].a_to_b.clone(), d.parts[0].b_to_a.clone()), (vec![1], vec![2]));
}

#[test]
fn neighbours_are_decided_again_only_when_the_revision_goes_up_and_the_weights_stay() {
    let original = Original::Linear(heat_step(8, 1, 0.2, Format::F64));
    let places = Places::sequence(8).unwrap();
    let devices = DeviceMapInput::from_yaml(ROW).unwrap();
    let mut c = sn::convert(&original, &places, &devices, &settings()).unwrap();
    assert_eq!(c.kind, PlanKind::StructureNative);
    let before = (c.plan.interfaces.clone(), c.sharing.weights_sha256.clone(), c.model.local.clone());
    let weights_files = |c: &sn::Converted| -> Vec<(String, String)> { c.artifacts.iter().filter(|(p, _)| p.ends_with(".weights.json")).cloned().collect() };
    let files = weights_files(&c);
    let mut resource = devices.resource().unwrap();
    // nothing observed: the same revision, nothing decided
    assert!(!c.redecide(&resource).unwrap());
    assert_eq!(c.plan.interfaces, before.0);
    // the wire between the second and the third device stops carrying anything
    assert!(resource.set_observed_strength("wire-12", Rational::ZERO).unwrap());
    assert!(c.redecide(&resource).unwrap());
    assert_eq!(c.decided.revision, resource.revision);
    assert_ne!(c.plan.interfaces, before.0);
    assert_eq!(c.plan.interfaces.len(), before.0.len() - 1);
    assert!(!c.decided.dropped.is_empty());
    // every interface left joins devices that talk directly
    let graph = resource.graph();
    for i in &c.plan.interfaces {
        let (a, b) = (graph.device(&i.link[0]).unwrap(), graph.device(&i.link[1]).unwrap());
        assert!(graph.direct(a, b).is_some());
    }
    // the small models were not rebuilt: same weights, same files, and they still give outputs
    assert_eq!(c.sharing.weights_sha256, before.1);
    assert_eq!(c.model.local, before.2);
    assert_eq!(weights_files(&c), files);
    let run = c.run(&[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]).unwrap();
    assert!(run.outputs.iter().all(|v| v.is_finite()));
    // the row is cut in two, so the global model no longer reaches every part: a passing state, reported, and
    // not a change of what the model is
    assert_eq!(c.degraded.len(), 2);
    assert_eq!(c.warnings.len(), 1);
    assert_eq!(c.warnings[0].code.as_str(), "W_DEGRADED");
    assert_eq!(c.kind, PlanKind::StructureNative);
    assert!(c.degraded.iter().all(|&p| run.corrections[p] == 0.0));
    assert!(run.exchanged.iter().all(|&(a, b, _)| c.decided.are_neighbors(a, b)));
    // again without a change: nothing happens
    let again = c.plan.interfaces.clone();
    assert!(!c.redecide(&resource).unwrap());
    assert_eq!(c.plan.interfaces, again);
}

#[test]
fn a_model_that_reads_less_far_than_its_target_travels_is_refused() {
    let (original, places, devices) = heat_on_four();
    let target = |c: u64| Target { kind: "wave".to_string(), c: Rational::from_int(c), dt: Rational::ONE, spacing: Rational::ONE };
    let e = sn::convert(&original, &places, &devices, &Settings { target: Some(target(2)), ..settings() }).unwrap_err();
    assert_eq!(e.code.as_str(), "E_RECEPTIVE_FIELD");
    let json = e.to_json();
    assert!(json.contains('1') && json.contains('2'), "{json}");
    // c × dt ÷ spacing is rounded up
    let t = Target { kind: "wave".to_string(), c: Rational::new(3, 2).unwrap(), dt: Rational::ONE, spacing: Rational::ONE };
    assert_eq!(t.required_reach().unwrap(), 2);
    assert!(sn::convert(&original, &places, &devices, &Settings { target: Some(target(1)), ..settings() }).is_ok());
    // (#637) a halo of 2 is a permission, not a reach: this model's operators still read one place on each side
    let wide = |t: Option<Target>| sn::convert(&original, &places, &devices, &Settings { halo: 2, target: t, ..settings() });
    let c = wide(None).unwrap();
    let steps = places.graph(&Neighbors::Coupling).unwrap();
    assert!(c.direct && c.model.neighbors[3].len() > 2);
    assert_eq!(sn::check::reach(&c.model, &steps), 1);
    let e = wide(Some(target(2))).unwrap_err();
    assert_eq!((e.code.as_str(), e.to_json()), ("E_RECEPTIVE_FIELD", dyne_split::error::SplitError::receptive_field(1, 2).to_json()));
    // two rounds of the same operators do reach 2, and so does a model whose operators read two places away
    let mut twice = c.model.clone();
    twice.rounds = 2;
    assert_eq!(sn::check::reach(&twice, &steps), 2);
    let (n, line) = (16, Places::sequence(16).unwrap());
    let rows = (0..n).map(|i| (usize::saturating_sub(i, 2)..(i + 3).min(n)).map(|j| (j, if i == j { 0.6 } else { 0.1 })).collect()).collect();
    let far = Original::Linear(LinearModel { format: Format::F64, inputs: n, rows, constant: vec![0.0; n] });
    let c = sn::convert(&far, &line, &DeviceMapInput::from_nodes(2).unwrap(), &Settings { halo: 2, target: Some(target(2)), ..settings() }).unwrap();
    assert!(c.direct && sn::check::reach(&c.model, &line.graph(&Neighbors::Coupling).unwrap()) == 2);
    // a network reads every neighbour it has
    let trained = sn::convert(&original, &places, &devices, &Settings { halo: 2, target: Some(target(2)), direct_conversion: false, hidden: 2, max_steps: 1, metric_threshold: None, ..settings() }).unwrap();
    assert!(!trained.direct && sn::check::reach(&trained.model, &steps) == 2);
}

/// (#637) The measure belongs to the neighbours it was made with.
#[test]
fn a_changed_neighbourhood_says_that_the_measure_is_an_old_one_until_it_is_measured_again() {
    let original = Original::Linear(heat_step(8, 1, 0.2, Format::F64));
    let places = Places::sequence(8).unwrap();
    let devices = DeviceMapInput::from_yaml(ROW).unwrap();
    let mut c = sn::convert(&original, &places, &devices, &Settings { recurrent: true, allow_unverified: true, ..settings() }).unwrap();
    let whole = c.equivalence.value;
    let mark = |c: &sn::Converted| c.plan.guarantees.task_metric.as_ref().unwrap().measured_at_revision;
    assert!(whole > 0.999999 && mark(&c).is_none() && !c.plan_json().contains("measured_at_revision"));
    let mut resource = devices.resource().unwrap();
    let first = resource.revision;
    let cut = |r: &mut dyne_split::resource::Resource, s: Rational| ["wire-01", "wire-12", "wire-23"].iter().for_each(|w| assert!(r.set_observed_strength(w, s).unwrap()));
    cut(&mut resource, Rational::ZERO);
    assert!(c.redecide(&resource).unwrap());
    assert!(c.plan.interfaces.is_empty() && c.degraded.len() == 3);
    // the old value is kept as what it is: of the first revision
    assert_eq!((c.equivalence.value, mark(&c)), (whole, Some(first)));
    assert!(c.plan_json().contains(&format!("\"measured_at_revision\":{first}")));
    // a directory says it too, and keeps saying it
    let dir = std::env::temp_dir().join(format!("dyne-old-measure-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    c.write(&dir).unwrap();
    std::fs::write(dir.join("graph.dcg"), dyne_split::dcg::to_text(&c.coupling)).unwrap();
    let live = sn::live::Live::from_dir(&dir).unwrap();
    assert_eq!(mark(live.converted()), Some(first));
    std::fs::remove_dir_all(&dir).unwrap();
    // the same neighbours again: the value holds again
    let mut back = c.clone();
    let mut whole_again = resource.clone();
    cut(&mut whole_again, Rational::ONE);
    assert!(back.redecide(&whole_again).unwrap());
    assert_eq!((back.equivalence.value, mark(&back)), (whole, None));
    // measured with the present neighbours: what the cut costs, which is the value of a fresh measurement
    let value = c.measure_again(&original).unwrap();
    assert!(value < 0.95, "{value}");
    assert_eq!((c.equivalence.value, mark(&c)), (value, None));
    assert_eq!(c.plan.guarantees.task_metric.as_ref().unwrap().value, format!("{value:?}"));
    // and now the whole neighbourhood is the one that was not measured
    assert!(c.redecide(&whole_again).unwrap());
    assert!(mark(&c).is_some_and(|r| r > first));
    // another model, or other data, is no measure of this conversion
    let other = Original::Linear(heat_step(9, 1, 0.2, Format::F64));
    assert_eq!(c.measure_again(&other).unwrap_err().code.as_str(), "E_BAD_INPUT");
}

#[test]
fn places_are_connected_by_couplings_by_nearest_places_or_by_radius() {
    let grid = Places::grid([3, 3, 1], 0.5).unwrap();
    let by_coupling = grid.graph(&Neighbors::Coupling).unwrap();
    assert_eq!(by_coupling.adj[4], vec![1, 3, 5, 7]);
    assert_eq!(by_coupling.adj[0], vec![1, 3]);
    assert_eq!(by_coupling.within(2).adj[0], vec![1, 2, 3, 4, 6]);
    let by_radius = grid.graph(&Neighbors::Radius { radius: Rational::parse("0.5").unwrap() }).unwrap();
    assert_eq!(by_radius, by_coupling);
    let wide = grid.graph(&Neighbors::Radius { radius: Rational::parse("0.75").unwrap() }).unwrap();
    assert_eq!(wide.adj[4].len(), 8);
    // the nearest two of a corner are its two grid neighbours; the relation is made symmetric
    let knn = grid.graph(&Neighbors::Knn { k: 2 }).unwrap();
    assert!(knn.adj[0].contains(&1) && knn.adj[0].contains(&3));
    for (a, list) in knn.adj.iter().enumerate() {
        assert!(list.iter().all(|&b| knn.adj[b].contains(&a)));
    }
    // positions alone have no couplings
    let loose = Places::from_positions(vec![[0.0; 3], [1.0, 0.0, 0.0]]).unwrap();
    assert_eq!(loose.graph(&Neighbors::Coupling).unwrap_err().code.as_str(), "E_BAD_INPUT");
    assert_eq!(loose.graph(&Neighbors::Knn { k: 1 }).unwrap().adj, vec![vec![1], vec![0]]);
    assert_eq!(Places::from_edges(2, &[(0, 5)]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    assert_eq!(Neighbors::parse("knn:4").unwrap(), Neighbors::Knn { k: 4 });
    assert_eq!(Neighbors::parse("radius:0.5").unwrap().text(), "radius:1/2");
    assert_eq!(Neighbors::parse("nearest").unwrap_err().code.as_str(), "E_BAD_INPUT");
}

fn trained_settings() -> Settings {
    Settings { direct_conversion: false, hidden: 8, batch: 8, max_steps: 600, metric_threshold: Some(Rational::new(9, 10).unwrap()), data: Data::generated(5, 96, Distribution::Uniform), ..Settings::default() }
}

#[test]
fn a_model_is_trained_when_the_jacobian_may_not_be_cut_out_and_two_trainings_give_the_same_bytes() {
    let original = Original::Linear(heat_step(4, 2, 0.2, Format::F64));
    let places = Places::grid([4, 2, 1], 1.0).unwrap();
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    let a = sn::convert(&original, &places, &devices, &trained_settings()).unwrap();
    assert!(!a.direct);
    assert!(a.equivalence.steps > 0 && a.equivalence.steps <= 600);
    assert!(a.equivalence.value >= 0.9, "{}", a.equivalence.value);
    assert_eq!(a.kind, PlanKind::StructureNative);
    assert!(a.sharing.shared);
    assert_eq!(a.sharing.reason, "trained");
    assert!(matches!(a.model.local, sn::Local::Shared(sn::Weights::Net(_))));
    assert!(a.structure.neighbor_only(true));
    // the measure the plan records is the measure of the model that was written
    let samples = sn::data::samples(&trained_settings().data, 8, 8).unwrap();
    let want: Vec<Vec<f64>> = samples.held_out.iter().map(|x| original.eval(x).unwrap()).collect();
    let got: Vec<Vec<f64>> = samples.held_out.iter().map(|x| a.model.run(x).unwrap().outputs).collect();
    assert_eq!(sn::data::one_minus_relative_l2(&got, &want), a.equivalence.value);
    assert_eq!(a.equivalence.data_sha256, samples.sha256);
    // fixed optimiser, seed and batch order, ordered sums: the same bytes again
    let b = sn::convert(&original, &places, &devices, &trained_settings()).unwrap();
    assert_eq!(a.plan_json(), b.plan_json());
    assert_eq!(a.artifacts, b.artifacts);
    // another seed gives other weights
    let c = sn::convert(&original, &places, &devices, &Settings { seed: 1, ..trained_settings() }).unwrap();
    assert_ne!(a.artifacts, c.artifacts);
}

#[test]
fn training_that_does_not_reach_the_threshold_in_its_steps_stops_with_the_measure() {
    let original = Original::Linear(heat_step(4, 2, 0.2, Format::F64));
    let places = Places::grid([4, 2, 1], 1.0).unwrap();
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    let s = Settings { max_steps: 1, metric_threshold: Some(Rational::parse("0.999999999").unwrap()), ..trained_settings() };
    let e = sn::convert(&original, &places, &devices, &s).unwrap_err();
    assert_eq!(e.code.as_str(), "E_TASK_METRIC");
    let json = e.to_json();
    for key in ["\"metric\":\"one_minus_relative_l2\"", "\"value\":", "\"threshold\":\"999999999/1000000000\"", "\"steps\":1"] {
        assert!(json.contains(key), "{key} in {json}");
    }
    // the same model with the Jacobian cut out reaches it without a step
    let direct = sn::convert(&original, &places, &devices, &Settings { direct_conversion: true, ..s }).unwrap();
    assert_eq!(direct.equivalence.steps, 0);
}

#[test]
fn a_model_fed_its_own_output_needs_a_gain_shown_to_be_below_one() {
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    let places = Places::sequence(6).unwrap();
    // every place keeps half of its value and takes a fifth of each neighbour's: every row and column sums to
    // at most 9/10
    let damped = |own: f64| {
        let n = 6;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = own;
            if i > 0 {
                a[i * n + i - 1] = 0.2;
            }
            if i + 1 < n {
                a[i * n + i + 1] = 0.2;
            }
        }
        Original::Linear(LinearModel::from_dense(Format::F64, n, &a, &vec![0.0; n]))
    };
    let s = Settings { recurrent: true, ..settings() };
    let c = sn::convert(&damped(0.5), &places, &devices, &s).unwrap();
    let st = &c.plan.guarantees.stability;
    assert_eq!((st.status.as_str(), st.method.as_str()), ("verified", "small_gain"));
    let product = Rational::parse(&st.evidence.iter().find(|(k, _)| k == "gain_product").unwrap().1).unwrap();
    assert!(product >= Rational::parse("0.9").unwrap() && product < Rational::parse("0.900001").unwrap(), "{}", product.text());
    // the heat step keeps the total: its gain is 1, which the bound cannot show to be below 1
    let heat = Original::Linear(heat_step(6, 1, 0.2, Format::F64));
    let e = sn::convert(&heat, &places, &devices, &s).unwrap_err();
    assert_eq!(e.code.as_str(), "E_STABILITY_UNVERIFIED");
    let c = sn::convert(&heat, &places, &devices, &Settings { allow_unverified: true, ..s }).unwrap();
    assert_eq!(c.plan.guarantees.stability.status, "unverified");
    assert!(c.plan_json().contains("\"status\":\"unverified\""));
}

#[test]
fn shared_weights_are_laid_over_a_larger_domain_as_they_are() {
    let small_places = Places::grid([6, 6, 1], 1.0).unwrap();
    let original = Original::Linear(heat_step(6, 6, 0.2, Format::F32));
    let devices = DeviceMapInput::from_nodes(4).unwrap();
    let small = sn::convert(&original, &small_places, &devices, &settings()).unwrap();
    assert!(small.sharing.shared);
    let large_places = Places::grid([20, 20, 1], 1.0).unwrap();
    let large = small.deploy(&large_places, &devices).unwrap();
    // no weight changed: every small model of both domains has the same weights file
    assert_eq!(large.model.local, small.model.local);
    assert!(large.sharing.weights_sha256.iter().all(|h| h == &small.sharing.weights_sha256[0]));
    assert_eq!(large.deployed_from_places, Some(36));
    assert_eq!(large.plan.global.as_ref().unwrap().form.as_deref(), Some("size_free"));
    assert!(large.plan_json().contains("\"deployed_from_places\":36"));
    assert_eq!(large.kind, PlanKind::StructureNative);
    // the 6 x 6 input laid into the 20 x 20 domain at (7, 9), the corrections held at the same value: inside the
    // window, one place away from its edge, the outputs have the same bits
    let x: Vec<f64> = (0..36).map(|i| ((i * 7 % 11) as f64 - 5.0) * 0.125).collect();
    let mut wide = vec![0.0; 400];
    for y in 0..6 {
        for xx in 0..6 {
            wide[(7 + xx) + 20 * (9 + y)] = x[xx + 6 * y];
        }
    }
    let a = small.model.run_with(&x, &[0.25; 4]).unwrap().outputs;
    let b = large.model.run_with(&wide, &[0.25; 4]).unwrap().outputs;
    for y in 1..5 {
        for xx in 1..5 {
            assert_eq!(a[xx + 6 * y].to_bits(), b[(7 + xx) + 20 * (9 + y)].to_bits(), "({xx}, {y})");
        }
    }
    // weights kept per place belong to their places
    let per_place = sn::convert(&original, &small_places, &devices, &Settings { share_weights: Some(false), ..settings() }).unwrap();
    assert!(!per_place.sharing.shared);
    assert_eq!(per_place.deploy(&large_places, &devices).unwrap_err().code.as_str(), "E_BAD_INPUT");
}

/// The twelve vertices and thirty edges of an icosahedron, as a declaration of places: a small mesh on a sphere.
fn icosahedron() -> String {
    let phi = (1.0 + 5f64.sqrt()) / 2.0;
    let mut v: Vec<[f64; 3]> = Vec::new();
    for s1 in [-1.0, 1.0] {
        for s2 in [-1.0, 1.0] {
            v.push([0.0, s1, s2 * phi]);
            v.push([s1, s2 * phi, 0.0]);
            v.push([s1 * phi, 0.0, s2]);
        }
    }
    let mut text = String::from("# an icosahedral mesh\n");
    for (k, p) in v.iter().enumerate() {
        text += &format!("place {k} {} {} {}\n", p[0], p[1], p[2]);
    }
    for a in 0..12 {
        for b in a + 1..12 {
            let d2: f64 = (0..3).map(|c| (v[a][c] - v[b][c]) * (v[a][c] - v[b][c])).sum();
            if (d2 - 4.0).abs() < 1e-9 {
                text += &format!("edge {a} {b}\n");
            }
        }
    }
    text
}

#[test]
fn a_network_on_a_mesh_is_converted_to_the_end_without_a_threshold_and_runs_split() {
    let places = Places::from_text(&icosahedron()).unwrap();
    assert_eq!((places.len(), places.edges.len()), (12, 30));
    let graph = places.graph(&Neighbors::Coupling).unwrap();
    assert!(graph.adj.iter().all(|a| a.len() == 5));
    // the original: one round of message passing over the mesh's edges with a tanh, then a linear read-out
    let n = 12;
    let mut first = vec![0.0; n * n];
    let mut second = vec![0.0; n * n];
    for i in 0..n {
        first[i * n + i] = 0.6;
        for &j in &graph.adj[i] {
            first[i * n + j] = 0.15;
        }
        second[i * n + i] = 1.25;
    }
    let net = dyne_split::dense::Network {
        layers: vec![
            dyne_split::dense::DenseLayer { n_in: n, n_out: n, act: 1, w: first, bias: vec![0.0; n] },
            dyne_split::dense::DenseLayer { n_in: n, n_out: n, act: 0, w: second, bias: vec![0.05; n] },
        ],
        weights_f32: false,
        clip: None,
        arithmetic: dyne_split::dense::Arithmetic::of(Format::F64),
    };
    let original = Original::Network(net);
    let devices = DeviceMapInput::from_nodes(3).unwrap();
    let s = Settings { metric_threshold: None, max_steps: 60, hidden: 6, batch: 8, data: Data::generated(2, 64, Distribution::Normal), ..Settings::default() };
    let c = sn::convert(&original, &places, &devices, &s).unwrap();
    // to the end: every step was done, whatever the measure
    assert!(!c.direct);
    assert_eq!(c.equivalence.steps, 60);
    assert_eq!(c.equivalence.threshold, None);
    assert!(c.equivalence.value.is_finite());
    assert!(c.plan_json().contains("\"threshold\":null"));
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&c.plan.to_json()).unwrap(), c.plan);
    // what it is called follows from the structure, not from the measure
    assert_eq!(c.kind, PlanKind::StructureNative);
    assert_eq!(c.conditions, Conditions { device_mapping: true, matching: true, neighbor_only: true, global_model: true });
    // it runs split: values go between neighbouring small models only, summaries up and corrections down
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).cos()).collect();
    let run = c.run(&x).unwrap();
    assert!(run.outputs.iter().all(|v| v.is_finite()));
    assert!(!run.exchanged.is_empty() && run.exchanged.iter().all(|&(a, b, _)| c.decided.are_neighbors(a, b)));
    assert_eq!((run.summaries.len(), run.corrections.len()), (3, 3));
    // a threshold that is not reached still fails when one is set
    let e = sn::convert(&original, &places, &devices, &Settings { metric_threshold: Some(Rational::parse("0.999999").unwrap()), max_steps: 1, ..s }).unwrap_err();
    assert_eq!(e.code.as_str(), "E_TASK_METRIC");
    // a declaration with a wrong line names it
    let e = Places::from_text("place 0 0 0 0\nplace 2 1 0 0\n").unwrap_err();
    assert!(e.to_json().contains("line 2"));
}

#[test]
fn places_can_hold_several_values() {
    // two values per place on a row of six places (a value and its rate): each place mixes its own two values
    // and takes a part of each neighbour's first value
    let (n, c) = (6, 2);
    let mut a = vec![0.0; (n * c) * (n * c)];
    let at = |i: usize, o: usize, j: usize, k: usize| (i * c + o) * (n * c) + j * c + k;
    for i in 0..n {
        a[at(i, 0, i, 0)] = 0.5;
        a[at(i, 0, i, 1)] = 0.25;
        a[at(i, 1, i, 0)] = -0.125;
        a[at(i, 1, i, 1)] = 0.75;
        for j in [i.wrapping_sub(1), i + 1] {
            if j < n {
                a[at(i, 0, j, 0)] = 0.1;
                a[at(i, 1, j, 0)] = 0.05;
            }
        }
    }
    let original = Original::Linear(LinearModel::from_dense(Format::F64, n * c, &a, &vec![0.0; n * c]));
    let places = Places::sequence(n).unwrap();
    let devices = DeviceMapInput::from_nodes(3).unwrap();
    let converted = sn::convert(&original, &places, &devices, &settings()).unwrap();
    assert!(converted.direct && converted.sharing.shared);
    assert_eq!((converted.model.values_in, converted.model.values_out), (2, 2));
    assert_eq!(converted.kind, PlanKind::StructureNative);
    // the summary has as many components as a place has values, within the limit
    assert_eq!(converted.plan.global.as_ref().unwrap().summary_dimension, 2);
    let x: Vec<f64> = (0..n * c).map(|k| ((k * 5 % 9) as f64 - 4.0) * 0.25).collect();
    let run = converted.model.run(&x).unwrap();
    for (got, want) in run.outputs.iter().zip(original.eval(&x).unwrap()) {
        assert!((got - want).abs() <= 1e-14, "{got} {want}");
    }
    // an interface carries both values of every place read across it
    let pair = &converted.decided.parts[0];
    let i = &converted.plan.interfaces[0];
    assert_eq!(i.exchange.bytes_a_to_b, pair.a_to_b.len() as u64 * 2 * 8);
    // trained, with two values read and one given per place: the first value's rows of the same model
    let rows: Vec<f64> = (0..n).flat_map(|i| a[(i * c) * (n * c)..(i * c + 1) * (n * c)].to_vec()).collect();
    let narrower = Original::Linear(LinearModel::from_matrix(Format::F64, n, n * c, &rows, &vec![0.0; n]));
    let s = Settings { direct_conversion: false, metric_threshold: None, max_steps: 30, hidden: 5, batch: 4, ..settings() };
    let trained = sn::convert(&narrower, &places, &devices, &s).unwrap();
    assert_eq!((trained.model.values_in, trained.model.values_out), (2, 1));
    assert_eq!(trained.model.run(&x).unwrap().outputs.len(), n);
    assert_eq!(trained.kind, PlanKind::StructureNative);
    // a model whose values do not divide over the places is refused
    let odd = Original::Linear(LinearModel::from_matrix(Format::F64, 7, 7, &vec![1.0; 49], &vec![0.0; 7]));
    assert_eq!(sn::convert(&odd, &places, &devices, &settings()).unwrap_err().code.as_str(), "E_BAD_INPUT");
}

#[test]
fn an_image_s_patches_are_places_and_elements_without_a_place_go_through_the_global_model() {
    use dyne_split::dense::{Arithmetic, DenseLayer, Network};
    use dyne_split::sn::{Arrangement, Elements};
    // the original: an image of 2 colours, 4 by 4 pixels, and 3 numbers that belong to no place (an instruction);
    // it gives one value per pixel and 2 numbers for the whole image. Stored as the model stores it: colour by
    // colour, then the numbers without a place.
    let (inputs, outputs, hidden) = (2 * 16 + 3, 16 + 2, 12);
    let mut state = 9u64;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * 0.4
    };
    let net = Network {
        layers: vec![
            DenseLayer { n_in: inputs, n_out: hidden, act: 1, w: (0..inputs * hidden).map(|_| next()).collect(), bias: vec![0.0; hidden] },
            DenseLayer { n_in: hidden, n_out: outputs, act: 0, w: (0..hidden * outputs).map(|_| next()).collect(), bias: vec![0.1; outputs] },
        ],
        weights_f32: false,
        clip: None,
        arithmetic: Arithmetic::of(Format::F64),
    };
    let original = Original::Network(net);
    // patches of 2 by 2 pixels: 4 places in a 2 by 2 grid, 8 values read and 4 given per place
    let places = Places::grid([2, 2, 1], 1.0).unwrap();
    let mut in_places = Elements::image(2, 4, 4, 2).unwrap();
    in_places.extend([None; 3]);
    let mut out_places = Elements::image(1, 4, 4, 2).unwrap();
    out_places.extend([None; 2]);
    let elements = Elements { inputs: in_places, outputs: out_places };
    let a = Arrangement::new(Some(&elements), 4, inputs, outputs, false).unwrap();
    assert_eq!((a.values_in, a.values_out, a.free_in, a.free_out), (8, 4, 3, 2));
    // pixel (x, y) of colour c is element c * 16 + y * 4 + x; the first place holds the top-left patch
    assert_eq!(&a.inputs[..8], &[0, 1, 4, 5, 16, 17, 20, 21]);
    assert_eq!(&a.inputs[32..], &[32, 33, 34]);
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    let s = Settings { elements: Some(elements.clone()), metric_threshold: None, max_steps: 40, hidden: 6, batch: 4, data: Data::generated(4, 32, Distribution::Uniform), ..Settings::default() };
    let c = sn::convert(&original, &places, &devices, &s).unwrap();
    assert_eq!(c.equivalence.steps, 40);
    assert_eq!(c.kind, PlanKind::StructureNative);
    assert_eq!(c.model.free(), (3, 2));
    assert!(c.structure.global_reads_summaries_only);
    // an input in the model's own order gives an output in the model's own order
    let x: Vec<f64> = (0..inputs).map(|k| ((k * 3 % 11) as f64 - 5.0) / 5.0).collect();
    let y = c.run_original(&x).unwrap();
    assert_eq!(y.len(), outputs);
    assert!(y.iter().all(|v| v.is_finite()));
    // the numbers without a place reach the places only as the global model's corrections: changing one of
    // them changes no value that crosses between the small models, and no summary
    let mut other = x.clone();
    other[34] += 1.0;
    let (r1, r2) = (c.run(&c.arrangement.input(&x)).unwrap(), c.run(&c.arrangement.input(&other)).unwrap());
    assert_eq!(r1.summaries, r2.summaries);
    assert_eq!(r1.exchanged, r2.exchanged);
    assert_ne!(r1.corrections, r2.corrections);
    assert_eq!(r1.free_outputs.len(), 2);
    assert_ne!(r1.free_outputs, r2.free_outputs);
    // training moved the weights that read them (they start as they were drawn, the outputs' weights at zero)
    assert!(c.model.global.as_ref().unwrap().free_w.iter().any(|&w| w != 0.0));
    // two conversions give the same bytes
    assert_eq!(sn::convert(&original, &places, &devices, &s).unwrap().artifacts, c.artifacts);
    // without a global model the elements without a place have nowhere to go
    let e = sn::convert(&original, &places, &devices, &Settings { global: GlobalSetting::Forbid, ..s.clone() }).unwrap_err();
    assert_eq!(e.code.as_str(), "E_GLOBAL_WITHOUT_COARSE");
    // a declaration that gives the places different numbers of elements is refused
    let mut uneven = elements.clone();
    uneven.inputs[0] = None;
    let e = sn::convert(&original, &places, &devices, &Settings { elements: Some(uneven), ..s }).unwrap_err();
    assert_eq!(e.code.as_str(), "E_BAD_INPUT");
}

#[test]
fn a_part_of_a_converted_model_can_be_a_classical_solver_behind_the_same_interface() {
    // trained small models on four devices, the original a step of heat
    let (original, places, devices) = heat_on_four();
    let s = Settings { direct_conversion: false, hidden: 6, batch: 4, max_steps: 60, metric_threshold: None, data: Data::generated(5, 32, Distribution::Uniform), ..Settings::default() };
    let before = sn::convert(&original, &places, &devices, &s).unwrap();
    let step = heat_step(8, 4, 0.2, Format::F64);
    let after = before.replace_solver(1, &step, &original).unwrap();
    // the part is recorded as classical; every other part, the global model, the interfaces and the kind stay
    let solvers: Vec<&str> = after.plan.parts.iter().map(|p| p.solver.as_str()).collect();
    assert_eq!(solvers, ["neural", "classical", "neural", "neural"]);
    for (p, (a, b)) in before.plan.parts.iter().zip(&after.plan.parts).enumerate() {
        assert_eq!(a.artifact_sha256 == b.artifact_sha256, p != 1, "part {p}");
        assert_eq!(before.sharing.weights_sha256[p] == after.sharing.weights_sha256[p], p != 1, "part {p}");
    }
    assert_eq!(before.plan.interfaces, after.plan.interfaces);
    assert_eq!(before.plan.global, after.plan.global);
    assert_eq!((after.kind, after.conditions), (before.kind, before.conditions));
    assert!(after.artifacts.iter().any(|(name, text)| name == "parts/part-0001.weights.json" && text.contains("\"solver\":\"classical\"")));
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&after.plan.to_json()).unwrap(), after.plan);
    // the part's places now give the solver's own step (up to the order of its sums), the others what they gave
    let x: Vec<f64> = (0..32).map(|k| ((k * 7 % 13) as f64 - 6.0) / 6.0).collect();
    let (old, new, exact) = (before.run(&x).unwrap(), after.run(&x).unwrap(), step.eval(&x));
    assert_ne!(old.corrections[1], 0.0);
    for i in 0..32 {
        if after.model.part_of_place[i] == 1 {
            assert!((new.outputs[i] - exact[i]).abs() < 1e-14 && new.outputs[i] != old.outputs[i], "place {i}");
        } else {
            assert_eq!(new.outputs[i].to_bits(), old.outputs[i].to_bits(), "place {i}");
        }
    }
    assert_eq!((old.exchanged, old.summaries, old.corrections), (new.exchanged, new.summaries, new.corrections));
    // the measure is the new model's; with every part classical it is the original
    assert!(after.equivalence.value > before.equivalence.value);
    let all = (0..4).fold(before.clone(), |c, p| c.replace_solver(p, &step, &original).unwrap());
    assert!(all.equivalence.value > 1.0 - 1e-14, "{}", all.equivalence.value);
    assert_eq!(all.kind, PlanKind::StructureNative);
    // the coefficients of single places are not laid over another domain
    assert_eq!(after.deploy(&Places::grid([16, 4, 1], 1.0).unwrap(), &devices).unwrap_err().code.as_str(), "E_BAD_INPUT");

    // another number format, another number of values, or a solver that reads further than the part receives
    let mut far = step.clone();
    let place = after.model.places_of(1)[0];
    let distant = (0..32).find(|j| *j != place && !before.model.neighbors[place].contains(j)).unwrap();
    far.rows[place].push((distant, 0.1));
    for wrong in [heat_step(8, 4, 0.2, Format::F32), heat_step(4, 4, 0.2, Format::F64), far.clone()] {
        assert_eq!(before.replace_solver(1, &wrong, &original).unwrap_err().code.as_str(), "E_INTERFACE_MISMATCH");
    }
    // what a part does not compute does not matter to it
    let other = (0..4).find(|&p| p != 1).unwrap();
    assert!(before.replace_solver(other, &far, &original).is_ok());
    assert_eq!(before.replace_solver(4, &step, &original).unwrap_err().code.as_str(), "E_BAD_INPUT");
}

#[test]
fn a_classical_part_that_misses_the_threshold_or_the_stability_check_is_refused() {
    let (original, places, devices) = heat_on_four();
    let base = Settings { data: Data::generated(11, 64, Distribution::Normal), ..Settings::default() };
    let c = sn::convert(&original, &places, &devices, &base).unwrap();
    // a step of another problem is not the original's
    let wrong = heat_step(8, 4, 3.0, Format::F64);
    assert_eq!(c.replace_solver(0, &wrong, &original).unwrap_err().code.as_str(), "E_TASK_METRIC");
    // a model fed its own output: decaying heat has a gain below one, and a growing step in one part does not
    let scaled = |f: f64| {
        let mut m = heat_step(8, 4, 0.2, Format::F64);
        m.rows.iter_mut().flatten().for_each(|(_, a)| *a *= f);
        m
    };
    let decaying = Original::Linear(scaled(0.9));
    let c = sn::convert(&decaying, &places, &devices, &Settings { recurrent: true, metric_threshold: None, ..base }).unwrap();
    assert_eq!(c.replace_solver(2, &scaled(0.9), &decaying).unwrap().plan.guarantees.stability.status, "verified");
    assert_eq!(c.replace_solver(2, &scaled(1.5), &decaying).unwrap_err().code.as_str(), "E_STABILITY_UNVERIFIED");
}

#[test]
fn stability_is_worked_out_again_on_a_larger_domain() {
    // half of the own value and 0.4 of each neighbour's: two places cannot grow (0.9), a longer line can (1.3)
    let line = |n: usize| {
        let rows = (0..n).map(|i: usize| [i.checked_sub(1), Some(i), Some(i + 1).filter(|&j| j < n)].into_iter().flatten().map(|j| (j, if i == j { 0.5 } else { 0.4 })).collect()).collect();
        Original::Linear(LinearModel { format: Format::F64, inputs: n, rows, constant: vec![0.0; n] })
    };
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    let s = Settings { recurrent: true, ..settings() };
    let small = sn::convert(&line(2), &Places::sequence(2).unwrap(), &devices, &s).unwrap();
    assert_eq!(small.plan.guarantees.stability.status, "verified");
    let long = Places::sequence(20).unwrap();
    assert_eq!(small.deploy(&long, &devices).unwrap_err().code.as_str(), "E_STABILITY_UNVERIFIED");
    let mut allowed = small.clone();
    allowed.settings.allow_unverified = true;
    assert_eq!(allowed.deploy(&long, &devices).unwrap().plan.guarantees.stability.status, "unverified");
    // still two places: the same record as before
    assert_eq!(small.deploy(&Places::sequence(2).unwrap(), &devices).unwrap().plan.guarantees.stability, small.plan.guarantees.stability);
}
