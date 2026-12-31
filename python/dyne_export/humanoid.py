"""Which part of a humanoid's body every number of its whole-body controller belongs to (issue #561).

    python -m dyne_export.humanoid --policy policy.yaml --mjcf robot.xml --places parts|joints --out DIR

Written for the layout of Humaniom-WBC (Unitree G1, 29 joints; github.com/LogosIntelligenceLab/Humaniom-WBC), whose controller reads

    policy[535]    the pelvis's turning speed (7 times x 3), gravity seen from it (7 x 3), the joints' positions (7 x 29) and speeds
                   (7 x 29), the last actions (3 x 29)
    command[304]   the goal: the pelvis's position (8 times x 3) and orientation (8 x 6), the joints' positions (8 x 29)
    feedback[288]  the errors of the wrists and ankles (8 times x left wrist, right wrist, left ankle, right ankle x 9)

and gives action[29]. The joints' names and their order are read from `policy_joint_names` of policy.yaml, and who hangs on whom
from the robot's MJCF file. Neither file is part of this repository.

`--places parts` puts the numbers to five parts (the legs, the arms, the trunk with the pelvis), `--places joints` to every joint and the pelvis. Both write
`places.txt` and `elements.txt`, for `dyne sn-diagnose --places-file --elements-file --uneven-places`; `parts` also writes `limbs.txt` with a copy of the
robot's file, for `dyne partition --limbs-file`. A joint that the robot does not have or that is in no part ends with E_BAD_INPUT and the list of
all of them.

Needs PyYAML. Written by an AI assistant (Claude Code), 2026-12-31.
"""

import argparse
import os
import shutil
import sys
import xml.etree.ElementTree as ET

#: The parts and how the names of their joints begin.
PARTS = [
    ("left_leg", ("left_hip_", "left_knee_", "left_ankle_")),
    ("right_leg", ("right_hip_", "right_knee_", "right_ankle_")),
    ("trunk", ("waist_",)),
    ("left_arm", ("left_shoulder_", "left_elbow_", "left_wrist_")),
    ("right_arm", ("right_shoulder_", "right_elbow_", "right_wrist_")),
]
#: What the feedback is about, by the joint that moves it.
ENDS = ["left_wrist_yaw_joint", "right_wrist_yaw_joint", "left_ankle_roll_joint", "right_ankle_roll_joint"]
PELVIS = None


class BadInput(Exception):
    pass


def layout(joints):
    """The tensors as runs `(count, joint or PELVIS)`, one after the other."""
    each = [(1, j) for j in joints]
    ends = [(9, j) for j in ENDS]
    return {
        "input": [("policy", [(7 * 6, PELVIS)] + each * 17), ("command", [(8 * 9, PELVIS)] + each * 8), ("feedback", ends * 8)],
        "output": [("action", each)],
    }


def tree(path):
    """The robot's joints: `{name: (the joint or None (the root body) it hangs on, position)}`, and the root body's name."""
    root = ET.parse(path).getroot().find("worldbody")
    bodies = [] if root is None else root.findall("body")
    if len(bodies) != 1:
        raise BadInput(f"{path}: one body under <worldbody> is expected, not {len(bodies)}")
    joints = {}

    def walk(body, above, at):
        at = [a + float(b) for a, b in zip(at, (body.get("pos") or "0 0 0").split())]
        for j in body.findall("joint"):
            joints[j.get("name")] = (above, at)
            above = j.get("name")
        for b in body.findall("body"):
            walk(b, above, at)

    walk(bodies[0], PELVIS, [0.0, 0.0, 0.0])
    return joints, bodies[0].get("name")


def part_of(joint):
    """The number of a joint's part, or None."""
    if joint is PELVIS:
        return 2
    return next((k for k, (_, starts) in enumerate(PARTS) if joint.startswith(starts)), None)


def declare(names, mjcf, places):
    """The texts of the files, `{name: text}`, for the controller's joints `names` in their order."""
    joints, root = tree(mjcf)
    lost = [j for j in names if j not in joints]
    if lost:
        raise BadInput("joints of the controller that the robot does not have: " + ", ".join(lost))
    lost = [j for j in joints if part_of(j) is None] if places == "parts" else []
    if lost:
        raise BadInput("joints in no part of the body: " + ", ".join(lost))
    lost = [j for j in ENDS if j not in joints]
    if lost:
        raise BadInput("numbers without a place: feedback of " + ", ".join(lost))
    if places == "parts":
        place = part_of
        count = len(PARTS)
        own = [[at for j, (_, at) in joints.items() if part_of(j) == k] for k in range(count)]
        where = [[sum(a[c] for a in ats) / len(ats) for c in range(3)] if ats else [0.0] * 3 for ats in own]
    else:
        # (in the controller's order; a joint it does not move is of no use to it and has no place)
        number = {j: k for k, j in enumerate(names)}
        number[PELVIS] = len(names)
        place = number.__getitem__
        count = len(names) + 1
        where = [joints[j][1] for j in names] + [[0.0] * 3]

    def above(j):
        up = joints[j][0]
        while up is not PELVIS and places == "joints" and up not in names:
            up = joints[up][0]
        return up

    moved = joints if places == "parts" else names
    edges = sorted({tuple(sorted((place(j), place(above(j))))) for j in moved} - {(k, k) for k in range(count)})
    texts = {
        "places.txt": "".join(f"place {k} {x!r} {y!r} {z!r}\n" for k, (x, y, z) in enumerate(where)) + "".join(f"edge {a} {b}\n" for a, b in edges)
    }
    lines = []
    for side, tensors in layout(names).items():
        for _, runs in tensors:
            for n, j in runs:
                if lines and lines[-1][:2] == [side, place(j)]:
                    lines[-1][2] += n
                else:
                    lines.append([side, place(j), n])
    texts["elements.txt"] = "".join(f"{side} places {k} 1 {n}\n" for side, k, n in lines)
    if places == "parts":
        texts["limbs.txt"] = limbs(names, root)
    return texts


def limbs(names, root):
    out = ["mjcf robot.xml"]
    for name, starts in PARTS:
        out.append(" ".join(["part", name] + [s + "*" for s in starts] + ([root] if name == "trunk" else [])))
    out.append("joints motors " + " ".join(names))
    n = len(names)
    out += [f"input policy 0 42 at {root}", "input policy 42 joints motors x 17", f"input command 0 72 at {root}", "input command 72 joints motors x 8"]
    out += [f"input feedback {36 * t + 9 * k} 9 at {j}" for t in range(8) for k, j in enumerate(ENDS)]
    out.append("output action 0 joints motors")
    assert 42 + 17 * n == sum(c for c, _ in layout(names)["input"][0][1])
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", required=True, help="policy.yaml, for the joints' names in the controller's order")
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--places", choices=["parts", "joints"], default="parts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import yaml

    with open(args.policy, encoding="utf-8") as f:
        names = yaml.safe_load(f).get("policy_joint_names")
    try:
        if not names or len(set(names)) != len(names):
            raise BadInput("policy_joint_names is missing, empty or names a joint twice")
        texts = declare(names, args.mjcf, args.places)
    except BadInput as e:
        sys.exit(f"E_BAD_INPUT: {e}")
    os.makedirs(args.out, exist_ok=True)
    for name, text in texts.items():
        with open(os.path.join(args.out, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    if args.places == "parts":
        shutil.copyfile(args.mjcf, os.path.join(args.out, "robot.xml"))


if __name__ == "__main__":
    main()
