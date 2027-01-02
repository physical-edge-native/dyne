//! Every figure of a diagnosis (`dyne sn-diagnose`) against the same figure worked out here.
//!
//! The model is a matrix written down in this file. It notes every input it is given, so that the squares of its changes
//! can be added up again by the distance, for the places that were drawn and with the changes that were drawn. The far
//! responses are single numbers in rows and columns of their own: these numbers are then the singular values.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.

use dyne_split::error::SplitResult;
use dyne_split::sn::data::Rng;
use dyne_split::sn::diagnose::{diagnose, Domain, Evaluate, Port, Settings};
use dyne_split::sn::places::PlaceGraph;

/// Places 0 to 15 in a row, 16 to 19 in a row of their own. Inputs 20 and 21 and outputs 20 and 21 have no place.
const PLACES: usize = 20;
const ALL: usize = PLACES + 2;
const PARTS: [usize; PLACES] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2];

/// `(output, input, how strongly)`.
fn matrix() -> Vec<(usize, usize, f64)> {
    let mut a: Vec<(usize, usize, f64)> = (0..PLACES).map(|p| (p, p, 3.0)).collect();
    a.extend((0..PLACES - 1).filter(|&p| p != 15).map(|p| (p, p + 1, 1.5)));
    // part 0 reads places of part 1 that are far away, and one that no way leads to
    a.extend([(0, 10, 10.0), (1, 11, 4.0), (2, 12, 2.0), (3, 13, 1.0), (4, 17, 5.0)]);
    // part 1 reads one of part 0
    a.push((9, 2, 3.0));
    // the outputs without a place read places, and the inputs without one reach both kinds of outputs
    a.extend([(20, 5, 2.0), (21, 18, 1.0), (7, 20, 6.0), (20, 21, 2.5)]);
    a
}

struct Noted {
    ports: [Vec<Port>; 2],
    given: Vec<Vec<f64>>,
}

impl Evaluate for Noted {
    fn inputs(&self) -> &[Port] {
        &self.ports[0]
    }
    fn outputs(&self) -> &[Port] {
        &self.ports[1]
    }
    fn run(&mut self, samples: &[Vec<f64>]) -> SplitResult<Vec<Vec<f64>>> {
        self.given.extend(samples.iter().cloned());
        Ok(samples.iter().map(|x| changes(x)).collect())
    }
}

fn changes(x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; ALL];
    matrix().iter().for_each(|&(i, j, a)| y[i] += a * x[j]);
    y
}

fn distance(p: usize, q: usize) -> Option<usize> {
    ((p < 16) == (q < 16)).then(|| p.abs_diff(q))
}

fn near(what: &str, is: f64, should: f64) {
    assert!((is - should).abs() <= 1e-9 * (1.0 + should.abs()), "{what}: {is}, and {should} worked out here");
}

#[test]
fn every_figure_is_the_one_worked_out_here() {
    let port = |name: &str, elements: usize| Port { name: name.to_string(), elements, whole: false };
    let domain = Domain {
        graph: PlaceGraph { adj: (0..PLACES).map(|p| (0..PLACES).filter(|&q| distance(p, q) == Some(1)).collect()).collect() },
        place_of_input: (0..ALL).map(|e| (e < PLACES).then_some(e)).collect(),
        place_of_output: (0..ALL).map(|e| (e < PLACES).then_some(e)).collect(),
        part_of_place: PARTS.to_vec(),
    };
    let mut rng = Rng(11);
    let samples: Vec<Vec<f64>> = (0..4).map(|_| (0..ALL).map(|_| rng.normal()).collect()).collect();
    // the standard deviation of each tensor over all samples
    let deviation = |from: usize, to: usize| {
        let all: Vec<f64> = samples.iter().flat_map(|x| x[from..to].to_vec()).collect();
        let mean = all.iter().sum::<f64>() / all.len() as f64;
        (all.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / all.len() as f64).sqrt()
    };
    for probes in [PLACES, 7] {
        let mut model = Noted { ports: [vec![port("x", PLACES), port("words", 2)], vec![port("y", ALL)]], given: Vec::new() };
        let directions = 8;
        let d = diagnose(&mut model, &domain, samples.clone(), &Settings { seed: 3, probes, directions, ..Settings::default() }).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let what_changed: Vec<Vec<f64>> = model.given[1..].iter().map(|x| x.iter().zip(&model.given[0]).map(|(a, b)| a - b).collect()).collect();
        assert_eq!(model.given[0], samples[0]);

        // 1. the first runs: one place each, all different
        let mut by = vec![0.0; 16];
        let (mut no_way, mut without, mut drawn) = (0.0, 0.0, Vec::new());
        for x in &what_changed[..probes] {
            let moved: Vec<usize> = (0..ALL).filter(|&e| x[e] != 0.0).collect();
            assert!(moved.len() == 1 && moved[0] < PLACES && !drawn.contains(&moved[0]), "{moved:?}");
            drawn.push(moved[0]);
            for (e, v) in changes(x).iter().enumerate() {
                match (e < PLACES).then(|| distance(moved[0], e)) {
                    None => without += v * v,
                    Some(None) => no_way += v * v,
                    Some(Some(r)) => by[r] += v * v,
                }
            }
        }
        let placed = by.iter().sum::<f64>() + no_way;
        let mut sum = 0.0;
        for (r, within) in d.by_distance.within.iter().enumerate() {
            sum += by[r];
            near(&format!("{probes} places changed: the share within {r}"), *within, sum / placed);
        }
        assert!(by[d.by_distance.within.len()..].iter().all(|v| *v == 0.0), "no distance is left out");
        near("the share without a way", d.by_distance.unconnected, no_way / placed);
        near("the share of outputs without a place", d.outputs_without_place, without / (placed + without));
        assert_eq!((d.places, d.places_changed), (PLACES, probes));

        // 2. the numbers of `matrix`, times the deviation. Shares of the sum of squares, for part 0 of 146: 100, 125, 141, 145, 146
        let scale = deviation(0, PLACES);
        for (part, values, counts) in [(0, &[10.0, 5.0, 4.0, 2.0, 1.0][..], [3, 3, 4]), (1, &[3.0], [1, 1, 1]), (2, &[], [0, 0, 0])] {
            let r = &d.parts[part];
            assert_eq!((r.part, r.counts), (part, counts), "part {part}: how many values are needed");
            let shown: Vec<f64> = r.singular_values.iter().copied().filter(|v| *v > 1e-6).collect();
            assert_eq!(shown.len(), values.len(), "part {part}: {shown:?}");
            shown.iter().zip(values).for_each(|(a, b)| near(&format!("part {part}: a singular value"), *a, b * scale));
            let places: Vec<usize> = (0..PLACES).filter(|&p| PARTS[p] == part).collect();
            // far: not of the part and not beside it
            let far: Vec<usize> = (0..PLACES).filter(|&q| places.iter().all(|&p| distance(p, q).is_none_or(|d| d > 1))).collect();
            let squares = |of: &dyn Fn(usize) -> bool| matrix().iter().filter(|(i, j, _)| places.contains(i) && *j < PLACES && of(*j)).map(|x| x.2 * x.2).sum::<f64>();
            near(&format!("part {part}: the share of far inputs"), r.far_share, squares(&|j| far.contains(&j)) / squares(&|_| true));
            assert_eq!((&r.places, r.far_inputs), (&places, far.len()));
        }

        // 3. the last runs: the inputs without a place, all at once. The places that were not changed count as the others did
        let free = &what_changed[what_changed.len() - directions..];
        assert!(free.iter().all(|x| x[..PLACES].iter().all(|v| *v == 0.0) && x[PLACES] != 0.0 && x[PLACES + 1] != 0.0));
        let of_free = free.iter().flat_map(|x| changes(x)).map(|v| v * v).sum::<f64>() / directions as f64;
        let of_places = (placed + without) * PLACES as f64 / probes as f64;
        near("the share of the inputs without a place", d.without_place, of_free / (of_free + of_places));
        assert_eq!((d.inputs[0].share_alone, d.inputs[1].share_alone), (None, Some(d.without_place)));
        near("the deviation", d.inputs[1].deviation, deviation(PLACES, ALL));
        assert_eq!(d.runs as usize, model.given.len());
    }
}
