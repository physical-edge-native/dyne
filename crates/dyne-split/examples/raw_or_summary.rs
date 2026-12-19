//! Raw data or summaries (issue #503; design record `docs/design/2026-12-19-raw-data-or-summaries.md`): device
//! bytes and device energy per step when (a) every device sends its raw data to the central machine, or (b) every
//! device sends a summary it computes, swept over the raw bytes per device per step, R, with the scenes placed.
//!
//! Device energy (one device, one step): (a) `e_bit·8R·h_c`, (b) `e_bit·8S·h_s + e_op·(k·R + k0)`. One hop each
//! way to the central machine through the access point (h_c = h_s = 1). **The energy figures are placeholders**
//! until #247 measures them on 2026-12-23: `e_bit` = 1e-7 J per bit and `e_op` = 1e-9 J per operation, the
//! placeholders already used across dyne-split. The bytes do not depend on them.
//!
//! Scene inputs come from the coordinator's comment on #503 (2026-12-19). erg's leg: raw 31 B per sample (3
//! servos × 3 values × 2 B, a 6-axis IMU at 2 B per axis, the foot switch), the summary 136 B (13 f64 values and a
//! 24 B header) at the policy rate of 25 Hz, so R per summary = 31 B × (sampling rate / 25 Hz). Rates above 50 Hz are a
//! synthetic sweep. The summary's fixed operations k0 are an estimate: two per parameter of erg's 67-48-48-8 leg
//! network (6008 parameters). phot's room: placeholders until phot#85 (2027-01-17), from phot's first comparison: raw
//! 6336 B per step, a summary of 0.9–1.5 kB (changes above 5 mm; 1500 B used) or about 94 kB (all map changes), the
//! busiest device 19.1 million instructions per step.

const E_BIT: f64 = 1e-7; // J per bit, placeholder until #247
const E_OP: f64 = 1e-9; // J per operation, placeholder until #247
const H_C: f64 = 1.0;
const H_S: f64 = 1.0;

struct Scene {
    name: &'static str,
    s: f64,
    k: f64,
    k0: f64,
    points: Vec<(&'static str, f64)>,
}

fn e_raw(r: f64) -> f64 {
    E_BIT * 8.0 * r * H_C
}

fn e_sum(sc: &Scene, r: f64) -> f64 {
    E_BIT * 8.0 * sc.s * H_S + E_OP * (sc.k * r + sc.k0)
}

/// The energy crossover, if summarising a raw byte costs less than sending it.
fn crossover(sc: &Scene) -> Option<f64> {
    let denom = 8.0 * E_BIT * H_C - E_OP * sc.k;
    (denom > 0.0).then(|| (8.0 * E_BIT * sc.s * H_S + E_OP * sc.k0) / denom)
}

fn uj(e: f64) -> String {
    format!("{:.3} uJ", e * 1e6)
}

fn main() {
    let erg_point = |hz: f64| 31.0 * hz / 25.0;
    let scenes = [
        Scene {
            name: "erg's leg sensors, per-leg summary at 25 Hz",
            s: 136.0,
            k: 0.0,
            k0: 2.0 * 6008.0,
            points: vec![
                ("50 Hz (erg's firmware)", erg_point(50.0)),
                ("200 Hz (synthetic)", erg_point(200.0)),
                ("1 kHz (synthetic)", erg_point(1000.0)),
                ("50 Hz as 18 f64 values (144 B per sample)", 144.0 * 50.0 / 25.0),
            ],
        },
        Scene {
            name: "phot's room, changes above 5 mm (placeholder until phot#85)",
            s: 1500.0,
            k: 0.0,
            k0: 19.1e6,
            points: vec![("raw up from the robot", 6336.0)],
        },
        Scene {
            name: "phot's room, all map changes (placeholder until phot#85)",
            s: 94_000.0,
            k: 0.0,
            k0: 19.1e6,
            points: vec![("raw up from the robot", 6336.0)],
        },
    ];

    println!("Raw data or summaries (#503): device bytes and device energy per step, one device");
    println!("energy placeholders until #247: e_bit = {E_BIT:e} J/bit, e_op = {E_OP:e} J/op; h_c = h_s = 1");
    println!();
    println!("sweep: raw bytes R | (a) raw: bytes, energy | per scene (b) summary: bytes, energy");
    let mut r = 8.0f64;
    let mut grid = Vec::new();
    while r <= 1_048_576.0 {
        grid.push(r);
        r *= 2.0;
    }
    for &r in &grid {
        let mut line = format!("R {:>8} B | raw {:>8} B {:>14}", r, r, uj(e_raw(r)));
        for sc in &scenes {
            line += &format!(" | {:>6} B {:>14}", sc.s, uj(e_sum(sc, r)));
        }
        println!("{line}");
    }
    println!();
    let mut all_ok = true;
    for sc in &scenes {
        println!("{}", sc.name);
        println!("  summary S = {} B, k = {} op/B, k0 = {} op", sc.s, sc.k, sc.k0);
        println!("  bytes crossover: R = S = {} B", sc.s);
        match crossover(sc) {
            Some(x) => {
                // the sweep's crossover: the first grid R at which the summary uses less device energy
                let swept = grid.iter().copied().find(|&r| e_sum(sc, r) < e_raw(r));
                let ok = swept.is_none_or(|g| g >= x && g < 2.0 * x + 1e-9);
                all_ok &= ok;
                println!(
                    "  energy crossover: R*_E = {:.1} B (sweep: {}; within one step: {})",
                    x,
                    swept.map(|g| format!("{g} B")).unwrap_or("beyond 1 MiB".into()),
                    if ok { "yes" } else { "NO" }
                );
            }
            None => println!("  energy crossover: none (summarising a byte costs more than sending it)"),
        }
        for (label, r) in &sc.points {
            let (a, b) = (e_raw(*r), e_sum(sc, *r));
            println!(
                "  point {label}: R = {r} B; raw {} vs summary {}; bytes {} vs {}: the {} sends fewer bytes, the {} uses less device energy",
                uj(a),
                uj(b),
                r,
                sc.s,
                if *r > sc.s { "summary" } else { "raw" },
                if b < a { "summary" } else { "raw" }
            );
        }
    }
    println!();
    println!("light end, dyne's own results (the split side computes the whole model, not a summary):");
    println!("  #494 airflow, 16 devices: all central 512 B per step (8 B up, 24 B down per device); split by walls and places 690840 B per step");
    println!("  #470 network 48-48-48-16, three boards: all central 1152 B per inference; all on the boards 6912 B per inference");
    println!();
    // Hypotheses, as the design record states them (placeholder energy)
    let erg = &scenes[0];
    let erg_x = crossover(erg).expect("erg's crossover");
    // by construction: every point with more raw bytes than the summary sends fewer bytes as a summary
    let h1 = scenes.iter().all(|sc| sc.points.iter().filter(|(_, r)| *r > sc.s).all(|(_, r)| sc.s < *r));
    println!("RS-H1 (by construction) a summary smaller than the raw data sends fewer bytes: {}", if h1 { "held" } else { "refuted" });
    let h2 = scenes[0..2].iter().all(|sc| 8.0 * E_BIT * H_C > E_OP * sc.k);
    println!("RS-H2 the energy crossover exists for phot's room and erg's scene: {} (placeholder energy)", if h2 { "held" } else { "refuted" });
    let h3 = 8.0 < erg_x && erg_point(1000.0) > erg_x;
    println!(
        "RS-H3 #494's one reading (8 B) lies below the crossover and erg's 1 kHz scene ({} B) above it ({:.1} B): {} (placeholder energy)",
        erg_point(1000.0),
        erg_x,
        if h3 { "held" } else { "refuted" }
    );
    let room = &scenes[1];
    let h4 = e_sum(room, 6336.0) < e_raw(6336.0);
    println!(
        "RS-H4 at phot's measured raw size the summary uses less device energy: {} (placeholder energy and placeholder phot inputs)",
        if h4 { "held" } else { "refuted" }
    );
    println!("analytic and swept crossovers agree within one step: {}", if all_ok { "yes" } else { "NO" });
    if !all_ok {
        std::process::exit(1);
    }
}
