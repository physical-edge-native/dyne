//! How long it takes until the loss of a device is noticed (issue #643): by heartbeats of their own, or by the messages of every step.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::commands::main;

#[test]
fn the_loss_is_noticed_after_the_steps_the_setting_says() {
    let dir = std::env::temp_dir().join(format!("dyne-notice-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let run = |a: &[&str]| main(&a.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    std::fs::write(at("heat.toml"), "[problem]\nkind = \"heat\"\ngrid = [12, 8]\nspacing = 0.2\ndt = 0.01\nsteps = 90\n[coefficients]\nalpha = 0.5\n[boundary]\nkind = \"insulated\"\n").unwrap();
    let stop = "step_s: 0.01\nevents:\n  - {step: 20, stop_device: node1}\n  - {step: 70, start_device: node1}\n";
    for mode in ["exact", "realtime"] {
        run(&["partition", &at("heat.toml"), "--devices", "4", "--mode", mode, "--recovery", "rollback", "--checkpoint-interval", "5", "-o", &at(mode)].map(|x| if mode == "realtime" && x == "rollback" { "reconstruct" } else { x })).unwrap();
        let losses = |runtime: &str| {
            std::fs::write(at("rt.yaml"), runtime).unwrap();
            run(&["run", &at(mode), "--runtime", &at("rt.yaml"), "--stats", &at("stats.json"), "--record", &at("record")])?;
            assert!(run(&["replay", &at("record")]).unwrap().contains("\"first_difference\":null"), "{mode}: {runtime}");
            Ok::<_, dyne_split::error::SplitError>(std::fs::read_to_string(at("stats.json")).unwrap().split("\"losses\":").nth(1).unwrap().split(']').next().unwrap().to_string() + "]")
        };
        let of = |noticed: &str, after: &str| (format!("\"noticed_at_s\":{noticed},"), format!("\"after_s\":{after},"));
        for (setting, (noticed, after)) in [("", of("0.51", "0.3")), ("heartbeats: messages\n", of("0.24", "0.03")), ("heartbeats: messages\nlost_after_steps: 1\n", of("0.22", "0.01")), ("heartbeats: messages\nheartbeat_timeout_s: 0.05\n", of("0.27", "0.06"))] {
            let got = losses(&format!("{setting}{stop}")).unwrap();
            assert!(got.matches("\"device\":\"node1\"").count() == 1 && got.contains(&noticed) && got.contains(&after), "{mode} {setting:?}: {got}");
        }
        // a lost message is no sign of life; in the synchronous mode it is sent again until it comes
        if mode == "exact" {
            assert_eq!(losses("step_s: 0.01\nheartbeats: messages\nlost_after_steps: 1\ndrop_rate: 0.3\nseed: 2\n").unwrap(), "[]");
        } else {
            let some = losses("step_s: 0.01\nheartbeats: messages\nlost_after_steps: 1\ndrop_rate: 0.2\nseed: 2\n").unwrap();
            assert!(some.contains("\"stopped_at_s\":null"), "{some}");
        }
        for (wrong, named) in [("lost_after_steps: 2\n", "lost_after_steps"), ("heartbeats: messages\nheartbeat_interval_s: 0.1\n", "heartbeat_interval_s"), ("heartbeats: messages\nlost_after_steps: 2\nheartbeat_timeout_s: 1\n", "lost_after_steps"), ("heartbeats: messages\nlost_after_steps: 0\n", "at least 1"), ("heartbeats: messages\nclock: system\n", "heartbeat_timeout_s"), ("heartbeats: some\n", "own or messages")] {
            let e = losses(wrong).unwrap_err();
            assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains(named), "{wrong:?}: {}", e.message);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
