//! dyne-place: proposes where to put N distance-sensor devices in a room so that the room-shape computation sees as
//! much of the surfaces as possible, and reports the coverage it expects (issue #200, step 1). Simulator-side tool;
//! the model is described in src/placement.rs.
//!
//!   dyne-place --scene ROOM.txt --devices 6,8,10 [--h 0.1] [--max-range 4] [--max-incidence-deg 90] [--zones 8]
//!              [--radius 0.15] [--grid 0.1] [--clearance 0.2] [--out-scene PLACED.txt]
//!
//! For each N it prints one line "place: N devices, coverage C% (covered / samples), seen twice S%, reachable R%
//! (...)", where reachable is the most any placement can cover in the model. With
//! --out-scene, the plan of the largest N is written as a scene file that dyne-sim2d can run (4 sensor ids per
//! device, so at most 16 devices).

#[allow(dead_code)]
#[path = "../scene.rs"]
mod scene;
#[path = "../placement.rs"]
mod placement;

use placement::{plan, scene_text, PlanCfg};

fn main() {
    let mut scene_path: Option<String> = None;
    let mut ns: Vec<usize> = vec![6, 8, 10, 12, 16];
    let mut cfg = PlanCfg {
        step: 0.1,
        max_range: 4.0,
        max_incidence: 90f64.to_radians(),
        zones: 8,
        radius: 0.15,
        grid: 0.1,
        clearance: 0.2,
    };
    let mut out_scene: Option<String> = None;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        let val = args.get(i + 1).cloned().unwrap_or_else(|| panic!("{key} needs a value"));
        match key {
            "--scene" => scene_path = Some(val),
            "--devices" => ns = val.split(',').map(|t| t.trim().parse().expect("--devices N,N,...")).collect(),
            "--h" => cfg.step = val.parse().expect("--h <m>"),
            "--max-range" => cfg.max_range = val.parse().expect("--max-range <m>"),
            "--max-incidence-deg" => cfg.max_incidence = val.parse::<f64>().expect("--max-incidence-deg <deg>").to_radians(),
            "--zones" => cfg.zones = val.parse().expect("--zones <rays per pan position>"),
            "--radius" => cfg.radius = val.parse().expect("--radius <m>"),
            "--grid" => cfg.grid = val.parse().expect("--grid <m>"),
            "--clearance" => cfg.clearance = val.parse().expect("--clearance <m>"),
            "--out-scene" => out_scene = Some(val),
            _ => panic!("unknown option {key}"),
        }
        i += 2;
    }
    let path = scene_path.expect("--scene ROOM.txt is required");
    let text = std::fs::read_to_string(&path).expect("reading the scene file");
    let sc = scene::Scene::parse(&text);
    let nmax = *ns.iter().max().expect("--devices: at least one N");
    let p = plan(&sc, &cfg, nmax);
    println!(
        "place: room {path}, {} scoring points at {} m, reach {} m, incidence <= {:.0} deg, {} rays per pan, radius {} m, grid {} m, clearance {} m",
        p.samples,
        cfg.step,
        cfg.max_range,
        cfg.max_incidence.to_degrees(),
        cfg.zones,
        cfg.radius,
        cfg.grid,
        cfg.clearance
    );
    let pct = |k: usize| 100.0 * k as f64 / p.samples.max(1) as f64;
    for &n in &ns {
        if n > p.devices.len() {
            println!("place: {n} devices, more than the {} that add views in this model", p.devices.len());
            continue;
        }
        let d = p.devices.get(n.saturating_sub(1));
        let (covered, covered2) = d.map_or((0, 0), |d| (d.covered, d.covered2));
        println!(
            "place: {n} devices, coverage {:.1}% ({covered} / {}), seen twice {:.1}%, reachable {:.1}% ({} / {})",
            pct(covered),
            p.samples,
            pct(covered2),
            pct(p.reachable),
            p.reachable,
            p.samples
        );
    }
    let first_full = p.devices.iter().position(|d| d.covered == p.reachable).map(|k| k + 1);
    match first_full {
        Some(k) => println!("place: all reachable points are covered from {k} devices"),
        None => println!("place: {nmax} devices do not cover all reachable points"),
    }
    for (k, d) in p.devices.iter().enumerate() {
        println!(
            "device {k}: x {:.3} y {:.3} heading {} deg, covered so far {}, seen twice {}",
            d.x, d.y, d.heading_deg, d.covered, d.covered2
        );
    }
    if let Some(o) = out_scene {
        assert!(p.devices.len() <= 16, "--out-scene: at most 16 devices (sensor ids 0..63)");
        std::fs::write(&o, scene_text(&text, &p, 0.1)).expect("writing --out-scene");
        println!("place: wrote {o}");
    }
}
