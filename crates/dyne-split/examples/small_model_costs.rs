//! What one use of a small model costs a microcontroller (issue #574): instructions, memory, file and traffic, for the
//! trained form of several widths on a 16 by 16 grid over four parts. `small_model_costs.txt` has its output. The
//! instructions are `wasmi`'s count; a time follows only from a board's own speed, which is measured there.
//!
//!     cargo run --release -p dyne-split --example small_model_costs
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::part_module::module_memory;
use dyne_split::sn::boards::BoardModels;
use dyne_split::sn::run::Loaded;
use dyne_split::sn::{self, Data, Distribution, LinearModel, Original, Places, Settings};

fn main() {
    let side = 16usize;
    let n = side * side;
    let (places, devices) = (Places::grid([side, side, 1], 1.0).unwrap(), DeviceMapInput::from_nodes(4).unwrap());
    let rows: Vec<Vec<(usize, f64)>> = (0..n).map(|i| vec![(i, 0.9)]).collect();
    println!("format width | places per part | instructions per use, per place | memory (bytes) | file (bytes) | sent per use by a part (bytes, with headers)");
    for (format, hidden) in [(Format::F32, 4), (Format::F32, 8), (Format::F32, 16), (Format::F32, 32), (Format::F64, 32)] {
        let original = Original::Linear(LinearModel { format, inputs: n, rows: rows.clone(), constant: vec![0.0; n] });
        let settings = Settings { direct_conversion: false, metric_threshold: None, max_steps: 1, batch: 1, hidden, data: Data::generated(4, 2, Distribution::Uniform), ..Settings::default() };
        let c = sn::convert(&original, &places, &devices, &settings).unwrap();
        let dir = std::env::temp_dir().join(format!("dyne-small-model-costs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        c.write(&dir).unwrap();
        let loaded = Loaded::from_dir(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let boards = BoardModels::new(&loaded, &vec![0.5; n]).unwrap();
        let run = boards.run(1).unwrap();
        let places = loaded.parts[0].places_of(0).len() as u64;
        let m = module_memory(&boards.modules[0].bytes).unwrap();
        println!("{} {hidden} | {places} | {} {} | {} | {} | {}", format.name(), run.instructions[0], run.instructions[0] / places, m.linear, m.code, run.bytes_sent[0]);
    }
}
