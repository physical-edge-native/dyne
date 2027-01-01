//! A record holds all that its replay needs (issue #672): a part is computed again from its own values and what it received. Without one message, or one
//! flux, the replay differs at that step.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::commands::main;

const MAP: &str = "networks:\n  - {id: cable, kind: wired, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n";

fn head(kind: &str, grid: &str, steps: u32) -> String {
    format!("[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = 0.05\ndt = 0.001\nsteps = {steps}\n")
}

#[test]
fn every_message_of_a_record_is_needed() {
    let dir = std::env::temp_dir().join(format!("dyne-replay-record-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let run = |a: &[&str]| main(&a.iter().map(|x| x.to_string()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{a:?}: {}", e.message));
    std::fs::write(at("map.yaml"), MAP).unwrap();
    // places that conduct better take small steps of their own, and the flow turns round half way
    let alpha: Vec<&str> = (0..24).map(|p| if (9..15).contains(&p) { "1.5" } else { "0.1" }).collect();
    let cases = [
        ("heat", head("heat", "[12, 8]", 12) + "[coefficients]\nalpha = 0.5\n"),
        ("wave", head("wave", "[12, 8]", 12) + "[coefficients]\nc = 20\n"),
        ("small-steps", format!("[problem]\nkind = \"heat\"\ngrid = [24]\nspacing = 1\ndt = 1\nsteps = 12\nlocal_time_steps = true\n[coefficients]\nalpha = {{ values = [{}] }}\n", alpha.join(", "))),
        ("flow", head("advection_upwind", "[24]", 12) + "[flow]\nvelocity = [10]\nvelocity_schedule = [[6, -10]]\n[boundary]\nkind = \"periodic\"\n"),
    ];
    for (name, problem) in cases {
        let (file, out, rec) = (at(&format!("{name}.toml")), at(name), at(&format!("{name}-record")));
        std::fs::write(&file, problem).unwrap();
        run(&["partition", &file, "--devices", &at("map.yaml"), "--recovery", "none", "-o", &out]);
        run(&["run", &out, "--record", &rec]);
        let replay = || run(&["replay", &rec]);
        assert!(replay().contains("\"first_difference\":null"), "{name}: {}", replay());
        let record = std::path::Path::new(&rec).join("record.txt");
        let whole = std::fs::read_to_string(&record).unwrap();
        assert!(whole.starts_with("dyne-record 2\n"));
        assert_eq!(whole.contains("\nflux "), name == "small-steps");
        // without one thing that was received in step 8
        let lines: Vec<&str> = whole.lines().collect();
        let step = lines.iter().position(|l| l.starts_with("step 8 ")).unwrap();
        let received: Vec<usize> = (step + 1..lines.len()).take_while(|&i| !lines[i].starts_with("state ")).filter(|&i| lines[i].starts_with("message ") || lines[i].starts_with("flux ")).collect();
        assert!(received.len() >= 2, "{name}");
        let (all, mut shown) = (received.len(), 0);
        for gone in received {
            let text: String = lines.iter().enumerate().filter(|(i, _)| *i != gone).map(|(_, l)| format!("{l}\n")).collect();
            std::fs::write(&record, &text).unwrap();
            let missed = main(&["replay".to_string(), rec.clone()]);
            let (shows, text) = match missed {
                Ok(t) => (t.contains("{\"first_difference\":{\"step\":8,"), t),
                Err(e) => (e.code.as_str() == "E_BAD_INPUT" && e.message.contains("step 8: part"), e.message),
            };
            assert!(shows || name == "flow", "{name}, without {:?}: {text}", lines[gone]);
            shown += usize::from(shows);
        }
        // (once the flow has turned round the plan sends both ways, and a step reads what comes with the flow)
        assert_eq!(shown, if name == "flow" { all / 2 } else { all }, "{name}");
        // a record of an earlier version is read, and what its replay does not show is said
        let old: String = lines.iter().filter(|l| !l.starts_with("flux ")).map(|l| if *l == "dyne-record 2" { "dyne-record 1\n".to_string() } else { format!("{l}\n") }).collect();
        std::fs::write(&record, old).unwrap();
        assert!(replay().contains("\"first_difference\":null") && replay().contains("the record is of version 1"), "{name}: {}", replay());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
