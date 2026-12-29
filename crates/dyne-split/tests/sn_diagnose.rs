//! What a model's outputs depend on, measured on models whose answer is known by construction
//! (`dyne_split::sn::diagnose`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

#[allow(dead_code)]
mod common;

use std::path::{Path, PathBuf};

use dyne_split::json::Value;
use dyne_split::sn::data::Rng;

/// Places in a grid of 9 by 5 with two numbers each; three devices.
const NX: usize = 9;
const NY: usize = 5;
const N: usize = 2 * NX * NY;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-diagnose-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn main(args: &[&str]) -> Result<String, dyne_split::error::SplitError> {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

/// Every place reads itself and the places beside, above and below it; plus a term of this rank that joins all to all.
fn matrix(rank: usize) -> Vec<f64> {
    let mut rng = Rng(77);
    let mut a = vec![0.0; N * N];
    for p in 0..NX * NY {
        for q in 0..NX * NY {
            let steps = (p % NX).abs_diff(q % NX) + (p / NX).abs_diff(q / NX);
            if steps <= 1 {
                for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    a[(2 * p + i) * N + 2 * q + j] = if steps == 0 { 0.6 } else { 0.15 } * if i == j { 1.0 } else { 0.3 };
                }
            }
        }
    }
    for _ in 0..rank {
        let (u, v): (Vec<f64>, Vec<f64>) = ((0..N).map(|_| 0.1 * rng.normal()).collect(), (0..N).map(|_| 0.1 * rng.normal()).collect());
        for i in 0..N {
            for j in 0..N {
                a[i * N + j] += u[i] * v[j];
            }
        }
    }
    a
}

/// `y = A x`, plus `B w` for each of these matrices, `w` an input of 4 numbers of its own; in 32 bits.
fn model(a: &[f64], free: &[&[f64]]) -> Vec<u8> {
    let turned = |m: &[f64], rows: usize, cols: usize| -> Vec<f64> { (0..cols).flat_map(|j| (0..rows).map(move |i| m[i * cols + j])).collect() };
    let mut constants = vec![common::tensor("a", &[N, N], &turned(a, N, N), false)];
    let mut nodes = vec![common::node("MatMul", &["x", "a"], if free.is_empty() { "y" } else { "sum0" }, &[])];
    let mut inputs = vec![common::Input { name: "x", int: false, dims: &[Some(1), Some(N)] }];
    for (k, b) in free.iter().enumerate() {
        let (matrix, input) = (["b0", "b1"][k], ["w0", "w1"][k]);
        constants.push(common::tensor(matrix, &[4, N], &turned(b, N, 4), false));
        nodes.push(common::node("MatMul", &[input, matrix], ["p0", "p1"][k], &[]));
        nodes.push(common::node("Add", &[["sum0", "sum1"][k], ["p0", "p1"][k]], if k + 1 == free.len() { "y" } else { "sum1" }, &[]));
        inputs.push(common::Input { name: input, int: false, dims: &[Some(1), Some(4)] });
    }
    common::model_with(&nodes, &constants, &inputs, &["y"], false, 17)
}

/// Three samples of `n` numbers.
fn data(n: usize) -> String {
    let mut rng = Rng(5);
    (0..3).map(|_| (0..n).map(|_| format!("{:?}", rng.normal() as f32)).collect::<Vec<_>>().join(" ") + "\n").collect()
}

fn measured(dir: &Path, model: &[u8], n: usize, more: &[&str]) -> (Value, String) {
    let (onnx, samples, out) = (dir.join("m.onnx"), dir.join("data.txt"), dir.join("out.json"));
    std::fs::write(&onnx, model).unwrap();
    std::fs::write(&samples, data(n)).unwrap();
    let args = [&["sn-diagnose", s(&onnx), "--places", "9x5", "--devices", "3", "--data", s(&samples), "-o", s(&out)][..], more].concat();
    let text = main(&args).unwrap();
    let json = std::fs::read_to_string(&out).unwrap();
    // the same call gives the same bytes
    assert_eq!(main(&args).unwrap(), text);
    assert_eq!(std::fs::read_to_string(&out).unwrap(), json);
    (dyne_split::json::parse(&json).unwrap(), text)
}

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_arr().unwrap().iter().map(number).collect()
}

fn parts(v: &Value) -> Vec<Value> {
    v.get("far_response").unwrap().get("parts").unwrap().as_arr().unwrap().to_vec()
}

#[test]
fn a_model_that_reads_its_neighbours_has_nothing_far_away() {
    let dir = scratch("local");
    for more in [&[][..], &["--directions", "20"]] {
        let (v, text) = measured(&dir, &model(&matrix(0), &[]), N, more);
        let within = numbers(v.get("influence_by_distance").unwrap().get("all_outputs").unwrap().get("share_within").unwrap());
        // exactly: what an output does not read does not change it by one bit
        assert!(within[0] > 0.7 && within[0] < 0.95 && within[1] == 1.0, "{within:?}");
        assert_eq!(parts(&v).len(), 3);
        for p in parts(&v) {
            assert_eq!((number(p.get("far_share").unwrap()), p.get("singular_values_for_99_percent").unwrap().as_u64()), (0.0, Some(0)));
            assert!(p.get("far_inputs").unwrap().as_u64().unwrap() > 0);
        }
        assert!(text.contains("within 1: 100.0000 %"), "{text}");
        assert_eq!(number(v.get("share_of_inputs_without_place").unwrap()), 0.0);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_rank_of_what_joins_everything_comes_out() {
    let dir = scratch("rank");
    let a = matrix(4);
    for (more, kind) in [(&[][..], "every_input"), (&["--directions", "20"], "random_directions")] {
        let (v, _) = measured(&dir, &model(&a, &[]), N, more);
        assert_eq!(v.get("far_response").unwrap().get("columns").unwrap().as_str(), Some(kind));
        for p in parts(&v) {
            let singular = numbers(p.get("singular_values").unwrap());
            assert!(singular.windows(2).all(|w| w[0] >= w[1]));
            assert_eq!(singular.iter().filter(|&&x| x > 1e-4 * singular[0]).count(), 4, "{singular:?}");
            let needed = p.get("singular_values_for_99_percent").unwrap().as_u64().unwrap();
            assert!((1..=4).contains(&needed));
        }
    }
    // random directions give about the share of the responses that every input as a column gives
    let share = |more: &[&str]| parts(&measured(&dir, &model(&a, &[]), N, more).0).iter().map(|p| number(p.get("far_share").unwrap())).collect::<Vec<_>>();
    for (exact, drawn) in share(&[]).iter().zip(share(&["--directions", "22"])) {
        assert!(*exact > 0.0 && (exact - drawn).abs() < 0.5 * exact, "{exact} {drawn}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn inputs_without_a_place_have_their_share() {
    let dir = scratch("free");
    let (a, mut rng) = (matrix(0), Rng(3));
    let b: Vec<Vec<f64>> = [0.2, 0.05].iter().map(|size| (0..4 * N).map(|_| size * rng.normal()).collect()).collect();
    let onnx = model(&a, &[&b[0], &b[1]]);
    // where the numbers belong: two per place, then twice four without one
    let elements = dir.join("elements.txt");
    std::fs::write(&elements, format!("input places 0 {0} 2\ninput none 4\ninput none 4\noutput places 0 {0} 2\n", NX * NY)).unwrap();
    let (v, text) = measured(&dir, &onnx, N + 8, &["--elements-file", s(&elements)]);
    let inputs = v.get("inputs").unwrap().as_arr().unwrap();
    let sizes = inputs.iter().map(|i| number(i.get("standard_deviation").unwrap())).collect::<Vec<_>>();
    let square = |m: &[f64]| m.iter().map(|x| x * x).sum::<f64>();
    let of_places = square(&a) * sizes[0] * sizes[0];
    let of_free = [square(&b[0]) * sizes[1] * sizes[1], square(&b[1]) * sizes[2] * sizes[2]];
    let near = |is: f64, of_free: f64| {
        let should = of_free / (of_places + of_free);
        assert!((is - should).abs() < 0.15 * should + 0.02, "{is} {should}");
    };
    near(number(v.get("share_of_inputs_without_place").unwrap()), of_free[0] + of_free[1]);
    // each of the two alone
    assert_eq!(inputs[0].get("share_without_place_alone"), Some(&Value::Null));
    for k in 0..2 {
        near(number(inputs[k + 1].get("share_without_place_alone").unwrap()), of_free[k]);
    }
    assert!(text.contains("inputs without a place"), "{text}");
    // the influence of the places is what it was without them
    let within = numbers(v.get("influence_by_distance").unwrap().get("all_outputs").unwrap().get("share_within").unwrap());
    assert_eq!(within[1], 1.0);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn wrong_uses_are_named() {
    let dir = scratch("wrong");
    let (onnx, samples) = (dir.join("m.onnx"), dir.join("data.txt"));
    std::fs::write(&onnx, model(&matrix(0), &[])).unwrap();
    std::fs::write(&samples, data(N)).unwrap();
    let base = ["sn-diagnose", s(&onnx), "--devices", "3"];
    for (more, named) in [
        (&["--data", s(&samples)][..], "--places-file"),
        (&["--places", "9x5"], "--data"),
        (&["--places", "7x7", "--data", s(&samples)], "--elements-file"),
        (&["--places", "9x5", "--data", s(&samples), "--sample", "3"], "--data"),
        (&["--places", "9x5", "--data", s(&samples), "--directions", "0"], "--directions"),
        (&["--places", "9x5", "--data", s(&samples), "--run-with", "/there/is/no/such/program"], "--run-with"),
        (&["--places", "9x5", "--data", s(&samples), "--steps", "3"], "--steps"),
    ] {
        let e = main(&[&base[..], more].concat()).unwrap_err();
        assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains(named), "{more:?}: {}", e.message);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_division_can_be_given_and_the_places_of_every_part_are_listed() {
    let dir = scratch("division");
    let onnx = model(&matrix(0), &[]);
    let of = |v: &Value| parts(v).iter().map(|p| p.get("place_numbers").unwrap().as_arr().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect::<Vec<_>>()).collect::<Vec<_>>();
    // three equal blocks along the first axis
    let blocks: Vec<Vec<usize>> = (0..3).map(|b| (0..NX * NY).filter(|p| p % NX / 3 == b).collect()).collect();
    let (v, text) = measured(&dir, &onnx, N, &["--division", "3x1"]);
    assert_eq!(of(&v), blocks);
    assert_eq!(v.get("division").unwrap().as_str(), Some("given"));
    assert!(text.contains("places of part 0: 0-2 9-11 18-20 27-29 36-38\n"), "{text}");
    // the same from a file
    let file = dir.join("division.txt");
    let lines = |f: &dyn Fn(usize) -> usize| (0..NX * NY).map(|p| format!("{p} {}\n", f(p))).collect::<String>();
    std::fs::write(&file, lines(&|p| p % NX / 3)).unwrap();
    assert_eq!(measured(&dir, &onnx, N, &["--division", s(&file)]).0, v);
    // the matcher's own parts are listed too, every place once
    let (matched, _) = measured(&dir, &onnx, N, &[]);
    let mut all = of(&matched).concat();
    all.sort_unstable();
    assert_eq!((all, matched.get("division").unwrap().as_str()), ((0..NX * NY).collect(), Some("matched")));
    // refused: unequal blocks, not a part for every device, a place left out
    let (file_of_model, data) = (dir.join("m.onnx"), dir.join("data.txt"));
    let base = ["sn-diagnose", s(&file_of_model), "--places", "9x5", "--devices", "3", "--data", s(&data), "--division"];
    let refused = |division: &str| main(&[&base[..], &[division]].concat()).unwrap_err().message;
    assert!(refused("2x1").contains("equal blocks"));
    assert!(refused("1x5").contains("5 parts for 3 devices"));
    std::fs::write(&file, lines(&|_| 0)).unwrap();
    assert!(refused(s(&file)).contains("1 parts for 3 devices"));
    std::fs::write(&file, "0 0\n1 1\n2 2\n").unwrap();
    assert!(refused(s(&file)).contains("place 3"));
    std::fs::remove_dir_all(&dir).unwrap();
}
