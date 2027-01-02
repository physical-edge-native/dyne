//! Two rules at the places where they decide: how large a stable step may be, and which part owns the flux of a
//! one-way interface (issue #659).
//!
//! A limit is known only from both sides: a problem exactly at it, or a thousandth within it, has to be accepted, and
//! one a thousandth beyond it refused. The owner of a one-way interface is the part the flow comes from; where that
//! is always the part with the lower number too, a test cannot tell the two apart, so the flow goes all four ways here.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::entries::builtin_template;
use dyne_split::error::SplitError;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Partitioned, PlanOptions};
use dyne_split::problem_file;
use dyne_split::rational::Rational;
use dyne_split::template::{ProblemInstance, Template};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

fn split(template: &Template, inst: &ProblemInstance, n: usize) -> Result<Partitioned, SplitError> {
    partition_instance(template, inst, &DeviceMapInput::from_nodes(n).unwrap(), &Settings::default(), &PlanOptions::default())
}

/// Grids of one, two and three dimensions.
const GRIDS: [&[u32]; 3] = [&[24], &[9, 7], &[6, 5, 4]];

#[test]
fn a_step_is_accepted_up_to_its_limit_and_refused_beyond() {
    // (dx, dt) = (1/4, 1/50), so that a factor of either that is missing or taken twice shows
    let (dx, dt) = (r(1, 4), r(1, 50));
    for grid in GRIDS {
        let d = grid.len() as u128;
        // heat: alpha dt / dx² = alpha * 8/25 up to 1/(2d); wave: (c dt / dx)² = (c * 2/25)² up to 1/d;
        // advection: u dt / dx = u * 2/25 up to 1/d. `of(x)`: the coefficient at x times the limit
        let heat = |x: Rational| ProblemInstance::new(grid, dx, dt).with("alpha", x.checked_mul(r(25, 16 * d)).unwrap());
        let advection = |x: Rational| ["u_x", "u_y", "u_z"].iter().take(grid.len()).fold(ProblemInstance::new(grid, dx, dt), |i, u| i.with(u, x.checked_mul(r(25, 2 * d)).unwrap()));
        for (kind, of, limit) in [("heat", &heat as &dyn Fn(Rational) -> ProblemInstance, r(1, 2 * d)), ("advection_upwind", &advection, r(1, d))] {
            let template = builtin_template(kind).unwrap_or_else(|| dyne_split::template::equations::advection_upwind());
            for within in [r(999, 1000), r(1, 1)] {
                split(&template, &of(within), 2).unwrap_or_else(|e| panic!("{kind} {grid:?} at {} of its limit: {}", within.text(), e.to_json()));
            }
            let e = split(&template, &of(r(1001, 1000)), 2).err().unwrap_or_else(|| panic!("{kind} {grid:?} beyond its limit is split"));
            assert_eq!(e.code.as_str(), "E_UNSTABLE", "{}", e.to_json());
            assert_eq!(e.details.get("limit").unwrap().to_json(), format!("\"{}\"", limit.text()), "{kind} {grid:?}");
            assert_eq!(e.details.get("actual").unwrap().to_json(), format!("\"{}\"", limit.checked_mul(r(1001, 1000)).unwrap().text()), "{kind} {grid:?}");
        }
        // the wave's limit has a square root in two and three dimensions: c just below and just above it
        // (c * 2/25)² <= 1/d: c = 12.5, 8.8388..., 7.2168...
        let (below, above) = [((1250, 100), (1251, 100)), ((8838, 1000), (8839, 1000)), ((7216, 1000), (7217, 1000))][grid.len() - 1];
        let wave = builtin_template("wave").unwrap();
        split(&wave, &ProblemInstance::new(grid, dx, dt).with("c", r(below.0, below.1)), 2).unwrap_or_else(|e| panic!("wave {grid:?}: {}", e.to_json()));
        assert_eq!(split(&wave, &ProblemInstance::new(grid, dx, dt).with("c", r(above.0, above.1)), 2).err().expect("refused").code.as_str(), "E_UNSTABLE", "wave {grid:?}");
    }
    // the airflow: a relaxation time above 1/2, and not at it
    let lbm = builtin_template("lbm").unwrap();
    for grid in [&[12u32, 10][..], &[6, 5, 4]] {
        let of = |tau: Rational| split(&lbm, &ProblemInstance::new(grid, r(1, 1), r(1, 1)).with("tau", tau), 2);
        of(r(501, 1000)).unwrap_or_else(|e| panic!("airflow {grid:?}, just above 1/2: {}", e.to_json()));
        for tau in [r(1, 2), r(499, 1000)] {
            let e = of(tau).err().unwrap_or_else(|| panic!("airflow {grid:?} with a relaxation time of {} is split", tau.text()));
            assert_eq!((e.code.as_str(), e.details.get("limit").unwrap().to_json()), ("E_UNSTABLE", "\"1/2\"".to_string()));
        }
    }
}

#[test]
fn the_part_the_flow_comes_from_owns_a_one_way_interface() {
    let (nx, ny) = (14usize, 10usize);
    let mut higher = 0;
    for (ux, uy) in [(3.0, 2.0), (-3.0, 2.0), (3.0, -2.0), (-3.0, -2.0), (-3.0, 0.0), (0.0, -2.0)] {
        let text = format!("[problem]\nkind = \"advection_upwind\"\ngrid = [{nx}, {ny}]\nspacing = 0.1\ndt = 0.01\nsteps = 4\n\n[flow]\nvelocity = [{ux}, {uy}]\n");
        let f = problem_file::parse(&text).unwrap_or_else(|e| panic!("{e}"));
        let p = split(&f.template(), &f.instance, 4).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let part = &p.matching.part;
        // every face between two parts, and the part upstream of it
        let mut upstream = std::collections::BTreeMap::new();
        for v in 0..nx * ny {
            for (w, u) in [((v % nx + 1 < nx).then(|| v + 1), ux), ((v + nx < nx * ny).then(|| v + nx), uy)] {
                let Some(w) = w.filter(|&w| part[v] != part[w] && u != 0.0) else { continue };
                let from = if u > 0.0 { part[v] } else { part[w] };
                upstream.entry((part[v].min(part[w]), part[v].max(part[w]))).or_insert_with(std::collections::BTreeSet::new).insert(from);
            }
        }
        assert_eq!(p.plan.interfaces.iter().map(|i| (i.a, i.b)).collect::<Vec<_>>(), upstream.keys().copied().collect::<Vec<_>>(), "flow ({ux}, {uy}): the interfaces are where the flow crosses");
        for i in &p.plan.interfaces {
            let from = &upstream[&(i.a, i.b)];
            assert_eq!((i.exchange.bytes_a_to_b > 0, i.exchange.bytes_b_to_a > 0), (from.contains(&i.a), from.contains(&i.b)), "flow ({ux}, {uy}), parts {} and {}: who sends", i.a, i.b);
            if from.len() == 1 {
                assert_eq!(i.owner, from.first().copied(), "flow ({ux}, {uy}), parts {} and {}: the owner", i.a, i.b);
                higher += usize::from(from.contains(&i.b));
            }
        }
    }
    assert!(higher > 0, "the flow never comes from the part with the higher number");
}
