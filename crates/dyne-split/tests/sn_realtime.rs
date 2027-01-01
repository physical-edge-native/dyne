//! Converted models in the real-time mode (issue #590): with every message in time the run is the synchronous one, bit for bit, and a late or lost
//! message is replaced by the last one that came.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

mod common;

use common::late_messages;
use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::sn::realtime::{distance, moving, Given};
use dyne_split::sn::run::Loaded;
use dyne_split::sn::{self, Data, Distribution, LinearModel, Original, Places, Settings};

/// A step of heat on a line of 24 places, given to 4 devices as trained small models or with the step's own coefficients.
fn line(direct: bool) -> Loaded {
    let n = 24;
    let rows = (0..n).map(|i: usize| [i.checked_sub(1), Some(i), Some(i + 1).filter(|&j| j < n)].into_iter().flatten().map(|j| (j, if i == j { 0.5 } else { 0.24 })).collect()).collect();
    let step = LinearModel { format: Format::F64, inputs: n, rows, constant: (0..n).map(|i| if i == 0 { 0.1 } else { 0.0 }).collect() };
    let s = Settings { recurrent: true, allow_unverified: true, metric_threshold: None, direct_conversion: direct, max_steps: 60, hidden: 6, data: Data::generated(4, 64, Distribution::Uniform), ..Settings::default() };
    let c = sn::convert(&Original::Linear(step), &Places::sequence(n).unwrap(), &DeviceMapInput::from_nodes(4).unwrap(), &s).unwrap();
    let dir = std::env::temp_dir().join(format!("dyne-sn-realtime-{}-{direct}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    c.write(&dir).unwrap();
    let loaded = Loaded::from_dir(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    loaded
}

#[test]
fn a_model_that_reads_its_own_output_goes_on_with_late_values() {
    let first = vec![(0..24).map(|k| ((k * 5 % 7) as f64 - 3.0) / 3.0).collect()];
    for direct in [true, false] {
        let r = late_messages(if direct { "coefficients" } else { "trained" }, &line(direct), &Given::First(first.clone()));
        assert!(r.errors[0] == 0.0 && r.last.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn drawn_inputs_move_from_one_to_the_next() {
    let x = |s| moving(&[3, 50], 9, s);
    assert!(x(0)[1].len() == 50 && x(4) == x(4));
    let far = distance(&x(0), &x(8));
    assert!((0..8).all(|s| (distance(&x(s), &x(s + 1)) * 8.0 / far - 1.0).abs() < 0.9), "{far}");
}
