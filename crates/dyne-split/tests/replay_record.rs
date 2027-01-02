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
    let status = |a: &[&str]| std::process::Command::new(env!("CARGO_BIN_EXE_dyne")).args(a).output().unwrap().status.code().unwrap();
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
            // and a message that went to another part is missing just the same
            let Some((from, rest)) = lines[gone].strip_prefix("message ").and_then(|l| l.split_once(' ')) else { continue };
            let (to, rest) = rest.split_once(' ').unwrap();
            let third = (0..3).map(|p| p.to_string()).find(|p| p != from && p != to).unwrap();
            let text: String = lines.iter().enumerate().map(|(i, l)| if i == gone { format!("message {from} {third} {rest}\n") } else { format!("{l}\n") }).collect();
            std::fs::write(&record, &text).unwrap();
            let astray = main(&["replay".to_string(), rec.clone()]);
            assert_eq!(astray.map_or(true, |t| !t.contains("\"first_difference\":null")), shows, "{name}: {:?} to part {third}", lines[gone]);
        }
        // (once the flow has turned round the plan sends both ways, and a step reads what comes with the flow)
        assert_eq!(shown, if name == "flow" { all / 2 } else { all }, "{name}");
        // a record of an earlier version does not hold all this: it is refused, or replayed on request without ever being called equal. A record of this
        // version without its messages and with the first line of the earlier one is the same
        let old: String = lines.iter().filter(|l| !l.starts_with("flux ")).map(|l| if *l == "dyne-record 2" { "dyne-record 1\n".to_string() } else { format!("{l}\n") }).collect();
        let stripped: String = old.lines().filter(|l| !l.starts_with("message ")).map(|l| format!("{l}\n")).collect();
        for earlier in [&old, &stripped] {
            std::fs::write(&record, earlier).unwrap();
            let e = main(&["replay".to_string(), rec.clone()]).unwrap_err();
            assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.message.contains("version 1") && e.message.contains("--old-record"), "{name}: {}", e.message);
            let t = run(&["replay", &rec, "--old-record"]);
            assert_eq!(status(&["replay", &rec, "--old-record"]), 3, "{name}: not the status of a record that was checked");
            assert!(t.contains("does not show that the steps were computed right") && t.contains("{\"first_difference\":\"not_known\","), "{name}: {t}");
            assert!(!t.contains("equal") && !t.contains("null"), "{name}: {t}");
        }
        // a difference that it does show is named
        let at_state = old.find("\nstate ").unwrap() + 7;
        let digit = if old.as_bytes()[at_state] == b'0' { "1" } else { "0" };
        std::fs::write(&record, format!("{}{digit}{}", &old[..at_state], &old[at_state + 1..])).unwrap();
        assert!(run(&["replay", &rec, "--old-record"]).contains("the first difference from the record: step "), "{name}");
        assert_eq!(status(&["replay", &rec, "--old-record"]), 1, "{name}");
        // and nothing of this is for a record of this version
        std::fs::write(&record, &whole).unwrap();
        assert_eq!((status(&["replay", &rec]), status(&["replay", &rec, "--old-record"])), (0, 1), "{name}");
        assert!(main(&["replay".to_string(), rec.clone(), "--old-record".to_string()]).unwrap_err().message.contains("version 2"));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The realtime mode: what is used is the last value that arrived, so the record holds when each message arrived. Messages are taken out of one step, with and
/// without their arrival, or are said never to have come, or have another value.
#[test]
fn every_message_of_a_realtime_record_is_needed() {
    let dir = std::env::temp_dir().join(format!("dyne-replay-realtime-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let run = |a: &[&str]| main(&a.iter().map(|x| x.to_string()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{a:?}: {}", e.message));
    std::fs::write(at("map.yaml"), MAP).unwrap();
    std::fs::write(at("lossy.yaml"), "drop_rate: 0.1\nseed: 2\n").unwrap();
    let cases = [
        ("heat", head("heat", "[12, 8]", 14) + "[coefficients]\nalpha = 0.5\n"),
        ("wave", head("wave", "[12, 8]", 14) + "[coefficients]\nc = 20\n"),
        ("vibration", head("vibration", "[12, 8]", 14) + "[coefficients]\nk = 200000\nm = 1\n"),
        ("flow", head("advection_upwind", "[24]", 14) + "[flow]\nvelocity = [10]\n[boundary]\nkind = \"periodic\"\n"),
        ("airflow", head("lbm", "[12, 8]", 14) + "[coefficients]\ntau = 0.8\n[boundary]\nkind = \"periodic\"\n"),
    ];
    for (name, problem) in cases {
        let (file, out, rec) = (at(&format!("{name}.toml")), at(name), at(&format!("{name}-record")));
        std::fs::write(&file, problem).unwrap();
        run(&["partition", &file, "--devices", &at("map.yaml"), "--mode", "realtime", "--set", "latency_factor=1", "--allow-unverified", "-o", &out]);
        run(&["run", &out, "--runtime", &at("lossy.yaml"), "--record", &rec]);
        let record = std::path::Path::new(&rec).join("record.txt");
        let whole = std::fs::read_to_string(&record).unwrap();
        let lines: Vec<String> = whole.lines().map(str::to_string).collect();
        let step = lines.iter().position(|l| l.starts_with("step 8 ")).unwrap();
        let end = (step..lines.len()).find(|&i| lines[i].starts_with("state ")).unwrap();
        let messages: Vec<usize> = (step..end).filter(|&i| lines[i].starts_with("message ")).collect();
        let arrivals = (step..end).find(|&i| lines[i].starts_with("arrivals ")).unwrap();
        let came: Vec<&str> = lines[arrivals][9..].split(',').collect();
        assert!(came.len() == messages.len() && messages.len() >= 3, "{name}");
        let replay = |lines: &[String]| {
            std::fs::write(&record, lines.join("\n") + "\n").unwrap();
            main(&["replay".to_string(), rec.clone()])
        };
        assert!(replay(&lines).unwrap().contains("\"first_difference\":null"), "{name}");
        let shows = |r: Result<String, dyne_split::error::SplitError>| r.map_or(true, |t| !t.contains("\"first_difference\":null"));
        let mut needed = 0;
        for (k, &m) in messages.iter().enumerate() {
            let without = |of: &[&str]| {
                let mut l = lines.clone();
                l[arrivals] = format!("arrivals {}", of.join(","));
                l
            };
            let mut less = came.clone();
            less.remove(k);
            let (mut line, mut both) = (lines.clone(), without(&less));
            line.remove(m);
            both.remove(m);
            assert!(shows(replay(&line)), "{name}: {} taken out", lines[m]);
            let mut never = came.clone();
            never[k] = "-";
            let mut other = lines.clone();
            let last = other[m].pop().unwrap();
            other[m].push(if last == '0' { '1' } else { '0' });
            assert!(shows(replay(&other)), "{name}: another value in {}", lines[m]);
            let (gone, lost) = (shows(replay(&both)), came[k] == "-" || shows(replay(&without(&never))));
            // (one that brought the same numbers as the step before is not missed if it is said to be late)
            let news = !lines[..step].iter().rev().take_while(|l| !l.starts_with("step 7 ")).any(|l| *l == lines[m]);
            assert!(gone && (lost || !news), "{name}: {}", lines[m]);
            needed += usize::from(gone);
        }
        assert_eq!(needed, messages.len(), "{name}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
