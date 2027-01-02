//! The small models of a converted model as files for microcontrollers (`dyne_split::sn::boards`, issue #574): run here with
//! the global model as one more device, they give the bits of the converted model on one device.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::PathBuf;

use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::part_module::{module_memory, read_part_module};
use dyne_split::peer::Node;
use dyne_split::rational::Rational;
use dyne_split::sn::boards::{one_device, BoardModels};
use dyne_split::sn::run::Loaded;
use dyne_split::sn::{self, Converted, Data, Distribution, Elements, GlobalSetting, LinearModel, Original, Places, Settings};

fn load(name: &str, c: &Converted) -> Loaded {
    let dir: PathBuf = std::env::temp_dir().join(format!("dyne-sn-boards-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    c.write(&dir).unwrap();
    let loaded = Loaded::from_dir(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    loaded
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn input(n: usize) -> Vec<f64> {
    (0..n).map(|k| ((k * 5 % 17) as f64 - 8.0) / 8.0).collect()
}

fn quick() -> Settings {
    Settings { allow_unverified: true, metric_threshold: None, max_steps: 10, hidden: 5, batch: 4, data: Data::generated(4, 16, Distribution::Uniform), ..Settings::default() }
}

/// The parts' files and the global model against one device, `uses` uses of the model; and one device here against the
/// run of `dyne run`.
fn same_bits(name: &str, c: &Converted, uses: u64) -> BoardModels {
    compare(name, &load(name, c), uses)
}

fn compare(name: &str, loaded: &Loaded, uses: u64) -> BoardModels {
    let x = input(loaded.arrangement.elements_in);
    let (places, free) = one_device(loaded, &x, uses).unwrap();
    if uses == 1 {
        let all: Vec<f64> = places.iter().chain(&free).copied().collect();
        assert_eq!(bits(&loaded.arrangement.output_back(&all)), bits(&loaded.run_single(&x).unwrap()), "{name}");
    }
    let boards = BoardModels::new(loaded, &x).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
    let run = boards.run(uses).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
    let co = loaded.parts[0].values_out;
    for (p, values) in run.values.iter().enumerate() {
        let want: Vec<f64> = loaded.parts[p].places_of(p).iter().flat_map(|&i| places[i * co..(i + 1) * co].to_vec()).collect();
        assert_eq!(bits(values), bits(&want), "{name}, part {p}");
        assert!(want.iter().any(|v| *v != 0.0) && run.instructions[p] > 0);
    }
    assert_eq!(bits(&run.free_outputs), bits(&free), "{name}");
    boards
}

/// An image of 1 colour and 4 by 8 pixels with 2 numbers without a place in, one value per pixel and 1 number without a
/// place out, as a dense linear map.
fn image(format: Format, settings: Settings) -> Converted {
    let (inputs, outputs) = (34, 33);
    let a: Vec<f64> = (0..inputs * outputs).map(|k| ((k * 7 % 23) as f64 - 11.0) / 200.0).collect();
    let original = Original::Linear(LinearModel::from_matrix(format, outputs, inputs, &a, &vec![0.25; outputs]));
    let elements = Elements::from_text("input image 1 4 8 2\ninput none 2\noutput image 1 4 8 2\noutput none 1\n").unwrap();
    sn::convert(&original, &Places::grid([4, 2, 1], 1.0).unwrap(), &DeviceMapInput::from_nodes(4).unwrap(), &Settings { elements: Some(elements), ..settings }).unwrap()
}

#[test]
fn networks_in_both_formats_with_values_without_a_place() {
    for format in [Format::F32, Format::F64] {
        let mut loaded = load(&format!("image-{}", format.name()), &image(format, quick()));
        for rounds in [1, 3] {
            let name = format!("image-{}-{rounds}", format.name());
            // (the conversion trains models of one round; the form allows more)
            loaded.parts.iter_mut().for_each(|p| p.rounds = rounds);
            let boards = compare(&name, &loaded, 1);
            assert_eq!((boards.calls, boards.global_links.len()), (u64::from(rounds) + 1, 4), "{name}");
            assert!(boards.modules.iter().all(|m| module_memory(&m.bytes).unwrap().linear == 65536), "{name}");
        }
    }
}

#[test]
fn every_activation_has_the_functions_of_the_run_on_a_pc() {
    use dyne_split::sn::{Local, Weights};
    for format in [Format::F32, Format::F64] {
        let mut loaded = load(&format!("activations-{}", format.name()), &image(format, quick()));
        for act in 0..=mlp_core::ACT_MAX {
            for part in &mut loaded.parts {
                let Local::Shared(Weights::Net(w)) = &mut part.local else { panic!("trained networks") };
                w.phi.layers[0].act = act;
                w.psi.layers[0].act = (act + 1) % (mlp_core::ACT_MAX + 1);
            }
            compare(&format!("activation {act} in {}", format.name()), &loaded, 1);
        }
    }
}

/// Heat on a line: exact coefficients at every place, and a constant from outside at one end.
fn line(n: usize) -> LinearModel {
    let rows = (0..n).map(|i: usize| [i.checked_sub(1), Some(i), Some(i + 1).filter(|&j| j < n)].into_iter().flatten().map(|j| (j, if i == j { 0.5 } else { 0.25 })).collect()).collect();
    LinearModel { format: Format::F64, inputs: n, rows, constant: (0..n).map(|i| if i == 0 { 0.1 } else { 0.0 }).collect() }
}

#[test]
fn linear_weights_a_classical_part_and_no_global_model_for_several_uses() {
    let n = 12;
    let (step, places, devices) = (line(n), Places::sequence(n).unwrap(), DeviceMapInput::from_nodes(3).unwrap());
    let original = Original::Linear(step.clone());
    let convert = |s: Settings| sn::convert(&original, &places, &devices, &s).unwrap();
    let trained = convert(Settings { direct_conversion: false, ..quick() });
    same_bits("trained", &trained, 3);
    same_bits("mixed", &trained.replace_solver(1, &step, &original).unwrap(), 3);
    same_bits("direct", &convert(quick()), 3);
    same_bits("per-place", &convert(Settings { share_weights: Some(false), ..quick() }), 3);
    let without = same_bits("without", &convert(Settings { direct_conversion: false, global: GlobalSetting::Forbid, ..quick() }), 2);
    assert!(without.global_node().is_none() && without.calls == 1);
}

#[test]
fn a_part_the_global_model_does_not_reach_keeps_step_with_the_others() {
    let n = 12;
    let original = Original::Linear(line(n));
    let c = sn::convert(&original, &Places::sequence(n).unwrap(), &DeviceMapInput::from_nodes(3).unwrap(), &Settings { direct_conversion: false, ..quick() }).unwrap();
    let mut loaded = load("unreached", &c);
    loaded.reached[1] = false;
    let x = input(n);
    let want = one_device(&loaded, &x, 2).unwrap().0;
    let boards = BoardModels::new(&loaded, &x).unwrap();
    assert_eq!(boards.global_links.iter().map(|l| l.1).collect::<Vec<_>>(), [0, 2]);
    assert_eq!(bits(&boards.run(2).unwrap().values.concat()), bits(&want));
}

#[test]
fn a_part_with_four_or_eight_neighbours_and_the_global_model() {
    let n = 9;
    let original = Original::Linear(LinearModel { format: Format::F32, inputs: n * n, rows: (0..n * n).map(|i| vec![(i, 0.9)]).collect(), constant: vec![0.0; n * n] });
    let assignment = Some((0..n * n).map(|i| i % n / 3 + 3 * (i / n / 3)).collect());
    let nine = |neighbors| Settings { direct_conversion: false, assignment: assignment.clone(), neighbors, ..quick() };
    let convert = |s: &Settings| sn::convert(&original, &Places::grid([n, n, 1], 1.0).unwrap(), &DeviceMapInput::from_nodes(9).unwrap(), s).unwrap();
    // along the edges, and with the places across the corners
    for (name, neighbors, links) in [("nine", sn::Neighbors::Coupling, 5), ("corners", sn::Neighbors::Radius { radius: Rational::new(3, 2).unwrap() }, 9)] {
        let boards = same_bits(name, &convert(&nine(neighbors)), 1);
        assert_eq!(read_part_module(&boards.modules[4].bytes).unwrap().links.len(), links, "{name}");
    }
}

#[test]
fn what_a_board_cannot_run_is_refused_with_the_reason() {
    // a place in the middle with nine around it, a part each: with the global model ten links
    let n = 10;
    let rows = (0..n).map(|i: usize| vec![(i, 0.9)]).collect();
    let original = Original::Linear(LinearModel { format: Format::F32, inputs: n, rows, constant: vec![0.0; n] });
    let nine = Settings { direct_conversion: false, assignment: Some((0..n).collect()), ..quick() };
    let star: String = (0..n).map(|i| format!("place {i} {i} 0 0\n")).chain((1..n).map(|i| format!("edge 0 {i}\n"))).collect();
    let c = sn::convert(&original, &Places::from_text(&star).unwrap(), &DeviceMapInput::from_nodes(n).unwrap(), &nine).unwrap();
    let loaded = load("nine", &c);
    let e = BoardModels::new(&loaded, &input(n)).unwrap_err();
    assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.to_json().contains("part 0 has 9 neighbours and the global model, and a board has 9 links"), "{}", e.to_json());
    // an input of another length, and more than one use where the output is not the next input
    assert_eq!(BoardModels::new(&loaded, &input(3)).unwrap_err().code.as_str(), "E_BAD_INPUT");
    let image = load("image-uses", &image(Format::F32, quick()));
    assert_eq!(one_device(&image, &input(34), 2).unwrap_err().code.as_str(), "E_BAD_INPUT");
    // a message that does not fit: the global model takes summaries of its size only, and a board only its step's
    let boards = BoardModels::new(&image, &input(34)).unwrap();
    let (mut global, mut part) = (boards.global_node().unwrap(), boards.part_node(0).unwrap());
    for p in 0..boards.modules.len() {
        let (link, summary) = boards.part_node(p).unwrap().outbox().unwrap().pop().unwrap();
        assert!(global.inbox(link, &summary[..summary.len() - 8]).is_err());
        global.inbox(link, &summary).unwrap();
    }
    global.step().unwrap();
    let (link, early) = global.outbox().unwrap().remove(0);
    assert!(part.inbox(link, &early).is_err());
    // the files say which part they are, and who is at the other end of their links
    let config = read_part_module(&boards.modules[2].bytes).unwrap();
    assert_eq!((config.idx, config.links.last().unwrap().1), (2, boards.global_part));
}

/// A dense linear map from 3 numbers per place to 2, for 8 places, in `f32`.
fn three_to_two() -> Converted {
    let (inputs, outputs) = (24, 16);
    let a: Vec<f64> = (0..inputs * outputs).map(|k| ((k * 7 % 23) as f64 - 11.0) / 100.0).collect();
    let original = Original::Linear(LinearModel::from_matrix(Format::F32, outputs, inputs, &a, &vec![0.25; outputs]));
    let elements = Elements::from_text("input places 0 8 3\noutput places 0 8 2\n").unwrap();
    sn::convert(&original, &Places::grid([4, 2, 1], 1.0).unwrap(), &DeviceMapInput::from_nodes(3).unwrap(), &Settings { elements: Some(elements), ..quick() }).unwrap()
}

#[test]
fn new_input_at_every_use_and_its_records_give_the_bits_of_one_device() {
    use dyne_split::sn::feed::{replay, Record};
    let loaded = load("live", &three_to_two());
    let x = input(24);
    let boards = BoardModels::new(&loaded, &x).unwrap();
    // its outputs cannot be its next input
    assert!(boards.run(2).unwrap_err().to_json().to_string().contains("Step"));
    // what the file holds, then other values at every use
    let values = |u: u64, i: usize, c: usize| if u == 0 { x[3 * i + c] } else { ((u as usize * 13 + 5 * i + c) % 32) as f64 / 32.0 };
    let own: Vec<Vec<usize>> = (0..3).map(|p| loaded.parts[p].places_of(p)).collect();
    let part_input = |u: u64, p: usize| -> Vec<f64> { own[p].iter().flat_map(|&i| (0..3).map(move |c| (i, c))).map(|(i, c)| values(u, i, c)).collect() };
    let mut records = Vec::new();
    boards
        .run_with(4, &mut |u, p| (u > 0).then(|| part_input(u, p)), &mut |u, out| {
            let x: Vec<f64> = (0..24).map(|k| values(u, k / 3, k % 3)).collect();
            let want = one_device(&loaded, &x, 1).unwrap().0;
            for (p, out) in out.iter().enumerate() {
                let want: Vec<f64> = own[p].iter().flat_map(|&i| want[2 * i..2 * i + 2].to_vec()).collect();
                assert_eq!(bits(out), bits(&want), "use {u}, part {p}");
                records.push(Record { index: u, part: p, from_file: if u == 0 { own[p].len() as u64 } else { 0 }, age_ms: (u > 0).then_some((u, 10 * u)), input: part_input(u, p), output: out.clone() });
            }
        })
        .unwrap();
    assert_eq!(boards.input_size(1).unwrap(), (own[1].len(), 3));

    let good = replay(&loaded, &x, records.clone()).unwrap();
    assert_eq!((good.uses, good.incomplete, good.oldest_ms, good.from_file), (4, 0, Some(30), 1));
    // a use without the record of one part, and a record that came twice
    let mut short = records.clone();
    short[0] = short[11].clone();
    let short = replay(&loaded, &x, short).unwrap();
    assert_eq!((short.uses, short.incomplete), (3, 1));
    // one bit of one value, in what went in or came out
    for (k, input) in [(4, true), (7, false)] {
        let mut wrong = records.clone();
        let v = if input { &mut wrong[k].input[0] } else { &mut wrong[k].output[0] };
        *v = f64::from(f32::from_bits((*v as f32).to_bits() ^ 1 << 22));
        assert!(replay(&loaded, &x, wrong).unwrap_err().to_json().to_string().contains("E_PLAN_INVALID"), "{k}");
    }
    assert!(replay(&loaded, &x, records[..2].to_vec()).is_err());
}

#[test]
fn a_model_that_feeds_itself_goes_on_from_new_input_when_it_gets_some() {
    let n = 12;
    let original = Original::Linear(line(n));
    let loaded = load("mixed-input", &sn::convert(&original, &Places::sequence(n).unwrap(), &DeviceMapInput::from_nodes(3).unwrap(), &Settings { direct_conversion: false, ..quick() }).unwrap());
    let boards = BoardModels::new(&loaded, &input(n)).unwrap();
    let new: Vec<f64> = (0..n).map(|k| k as f64 / 8.0).collect();
    let run = boards.run_with(5, &mut |u, p| (u == 2).then(|| loaded.parts[p].places_of(p).iter().map(|&i| new[i]).collect()), &mut |_, _| {}).unwrap();
    assert_eq!(bits(&run.values.concat()), bits(&one_device(&loaded, &new, 3).unwrap().0));
}
