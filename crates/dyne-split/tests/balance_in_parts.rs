//! A controller converted into small models of the body's parts keeps a body up that falls by itself.
//!
//! How close a converted controller's outputs are to the original's on recorded samples does not say whether it does its
//! work: its errors come back to it through the body. Here the loop is closed. The body is made up: a trunk, two arms and a
//! tail with six joints, each of which falls over when left alone, leans to one side, and pushes joints of other parts. The
//! original controller holds every joint against all three, so a part has to know the joints of other parts: of the trunk, which
//! tells it, and of parts it is not joined to, which only the global model can pass on, as the parts exchange once. The
//! converted one runs divided over four devices at every step.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.

#[allow(dead_code)]
mod common;

use common::{int_attr, model_with, node, numbers, tensor, Input};
use dyne_split::sn::limbs::Ready;

const BODY: &str = r#"<mujoco><worldbody><body name="trunk"><freejoint name="root"/><joint name="bend"/><joint name="twist"/>
<body name="arm_l"><joint name="l"/></body><body name="arm_r"><joint name="r"/></body><body name="tail"><joint name="t1"/><joint name="t2"/></body>
</body></worldbody></mujoco>"#;
const LIMBS: &str = "mjcf body.xml
part trunk bend twist
part left l
part right r
part tail t1 t2
joints all bend twist l r t1 t2
input state 0 joints all x 2
output force 0 joints all
";
const JOINTS: usize = 6;
/// The pairs of joints that push each other: the trunk's with the other parts', and the left arm's with the tail's.
const PUSH: [(usize, usize); 6] = [(0, 2), (0, 3), (1, 4), (1, 5), (2, 4), (3, 5)];
/// What pulls every joint to one side.
const LEAN: [f64; JOINTS] = [1.5, -1.0, 2.0, -2.0, 1.5, -1.5];
/// Per second squared: how fast a joint falls, and how strongly a pair pushes.
const FALL: f64 = 2.0;
const PUSHES: f64 = 6.0;
const DT: f64 = 0.02;
/// A joint further than this from upright counts as fallen.
const FALLEN: f64 = 0.25;
/// 20 seconds.
const STEPS: usize = 1000;

/// `force[i] = sum of gain[i][j] * state[j] - LEAN[i]`: the joints' angles, then their speeds.
fn gain() -> Vec<f64> {
    let mut k = vec![0.0; JOINTS * 2 * JOINTS];
    for i in 0..JOINTS {
        k[i * 2 * JOINTS + i] = -(FALL + 4.0);
        k[i * 2 * JOINTS + JOINTS + i] = -4.0;
    }
    for (a, b) in PUSH {
        k[a * 2 * JOINTS + b] = -PUSHES;
        k[b * 2 * JOINTS + a] = -PUSHES;
    }
    k
}

/// How many steps the body stays up, and every joint's angle at every one of them.
fn loop_closed(controller: &mut dyn FnMut(&[f32]) -> Vec<f32>) -> (usize, Vec<Vec<f64>>) {
    let (mut angle, mut speed) = (vec![0.1, -0.05, 0.08, 0.06, -0.07, 0.09], vec![0.0; JOINTS]);
    let mut seen = Vec::new();
    for step in 0..STEPS {
        let state: Vec<f32> = angle.iter().chain(&speed).map(|&v| v as f32).collect();
        let force = controller(&state);
        let mut a: Vec<f64> = (0..JOINTS).map(|i| FALL * angle[i] + LEAN[i] + f64::from(force[i])).collect();
        for (i, j) in PUSH {
            a[i] += PUSHES * angle[j];
            a[j] += PUSHES * angle[i];
        }
        for i in 0..JOINTS {
            // a knock in every second of the run, each time at another joint
            speed[i] += DT * a[i] + if step % 50 == 25 && step / 50 % JOINTS == i { 0.2 } else { 0.0 };
            angle[i] += DT * speed[i];
        }
        seen.push(angle.clone());
        if angle.iter().any(|v| !(v.abs() < FALLEN)) {
            return (step, seen);
        }
    }
    (STEPS, seen)
}

#[test]
fn a_body_stays_up_with_the_converted_controller_and_falls_without_what_the_parts_tell_each_other() {
    let dir = std::env::temp_dir().join(format!("dyne-balance-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let k = gain();
    let original = |x: &[f32]| -> Vec<f32> { (0..JOINTS).map(|i| ((0..2 * JOINTS).map(|j| k[i * 2 * JOINTS + j] * f64::from(x[j])).sum::<f64>() - LEAN[i]) as f32).collect() };
    // the original does its work, and it is needed
    assert_eq!(loop_closed(&mut |x| original(x)).0, STEPS);
    assert!(loop_closed(&mut |_| vec![0.0; JOINTS]).0 < 100);

    std::fs::write(at("body.xml"), BODY).unwrap();
    std::fs::write(at("limbs.txt"), LIMBS).unwrap();
    std::fs::write(at("map.yaml"), "networks:\n  - {id: bus, kind: wired, devices: [d0, d1, d2, d3]}\ndevices:\n".to_string() + &(0..4).map(|d| format!("  - {{id: d{d}, class: cpu}}\n")).collect::<String>()).unwrap();
    // (the file's product has the state on the left: the gains by column)
    let by_column: Vec<f64> = (0..2 * JOINTS).flat_map(|j| (0..JOINTS).map(move |i| (i, j))).map(|(i, j)| k[i * 2 * JOINTS + j]).collect();
    let nodes = [node("Concat", &["state"], "x", &[int_attr("axis", 1)]), node("MatMul", &["x", "gain"], "held", &[]), node("Add", &["held", "lean"], "force", &[])];
    let model = model_with(&nodes, &[tensor("gain", &[2 * JOINTS, JOINTS], &by_column, false), tensor("lean", &[1, JOINTS], &LEAN.map(|v| -v), false)], &[Input { name: "state", int: false, dims: &[Some(1), Some(2 * JOINTS)] }], &["force"], false, 18);
    std::fs::write(at("controller.onnx"), model).unwrap();
    let samples: String = (0..3000).map(|s| numbers(70_000 + s, 2 * JOINTS).iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ") + "\n").collect();
    std::fs::write(at("samples.txt"), samples).unwrap();
    let args = ["partition", &at("controller.onnx"), "--ai-mode", "structure-native", "--convert-mode", "train", "--limbs-file", &at("limbs.txt"), "--data", &at("samples.txt"), "--devices", &at("map.yaml"), "-o", &at("out")];
    let more = ["--width", "32", "--summary-dim", "8", "--message-dim", "8", "--rounds", "1", "--batch", "64", "--learning-rate", "0.003", "--max-steps", "3000"];
    dyne_split::commands::main(&args.iter().chain(&more).map(|a| a.to_string()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{}", e.to_json()));

    let ready = Ready::from_dir(&dir.join("out")).unwrap();
    assert!(ready.plan.parts.len() == 4 && ready.plan.global.is_some() && ready.plan.kind == "structure_native");
    let divided = |alone: bool| {
        loop_closed(&mut |x| {
            let (force, _) = ready.split(x, alone).unwrap();
            assert_eq!(force, ready.single(x, alone), "the divided controller is the one on one device");
            force
        })
    };
    let (up, path) = divided(false);
    assert_eq!(up, STEPS, "the body fell");
    // the same weights without messages and corrections
    assert!(divided(true).0 < STEPS / 2, "the parts do not need each other: this body shows nothing");
    // twice the same, bit for bit
    assert!(divided(false).1.iter().flatten().map(|v| v.to_bits()).eq(path.iter().flatten().map(|v| v.to_bits())));
    std::fs::remove_dir_all(&dir).unwrap();
}
