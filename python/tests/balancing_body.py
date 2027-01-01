"""A made-up body for the closed loop of dyne_export.imitate: a trunk that tips over, with two legs and two arms whose joints do too, and a controller that
holds it up while the joints follow a motion (issue #561). Not a model of any robot. Written by an AI assistant (Claude Code), 2026-12-31."""

import numpy as np

PARTS = {"leg_a": ["a1", "a2", "a3"], "leg_b": ["b1", "b2", "b3"], "trunk": ["w1", "w2"], "arm_a": ["c1", "c2"], "arm_b": ["d1", "d2"]}
JOINTS = [j for js in PARTS.values() for j in js]
N = len(JOINTS)
STEP = 0.02


def limbs():
    """The declaration for `dyne partition --limbs-file` and the body's file."""
    chain = lambda js, inside="": "".join(f'<body name="link_{j}"><joint name="{j}"/>' for j in js) + inside + "</body>" * len(js)
    arms = chain(PARTS["arm_a"]) + chain(PARTS["arm_b"])
    xml = '<mujoco><worldbody><body name="pelvis">' + chain(PARTS["leg_a"]) + chain(PARTS["leg_b"]) + chain(PARTS["trunk"], arms) + "</body></worldbody></mujoco>"
    text = "mjcf body.xml\n" + "".join(f"part {p} {' '.join(js)}{' pelvis' if p == 'trunk' else ''}\n" for p, js in PARTS.items())
    text += "joints all " + " ".join(JOINTS) + "\ninput state 0 joints all x 2\n" + f"input state {2 * N} 2 at pelvis\n" + "input goal 0 joints all\noutput action 0 joints all\n"
    return text, xml


def dynamics():
    """`x' = a x + b u` over one step, x: the joints' angles, their speeds, the trunk's tilt and its speed."""
    a, b = np.zeros((2 * N + 2,) * 2), np.zeros((2 * N + 2, N))
    part = [p for p, js in enumerate(PARTS.values()) for _ in js]
    for j in range(N):
        a[j, N + j] = 1
        a[N + j, j], a[N + j, N + j], a[N + j, 2 * N] = 6, -0.5, 4
        for k in range(N):
            if abs(j - k) == 1 and part[j] == part[k]:
                a[N + j, k] += 3
        b[N + j, j] = 20
        # the legs hold the trunk, the arms pull at it
        a[2 * N + 1, j] = -2.0 if part[j] < 2 else 1.0
    a[2 * N, 2 * N + 1], a[2 * N + 1, 2 * N] = 1, 6
    return np.eye(len(a)) + STEP * a, STEP * b


def gains():
    """The gains that minimise the squares of the state and the drive (iterated Riccati equation)."""
    a, b = dynamics()
    p = np.eye(len(a))
    for _ in range(2000):
        k = np.linalg.solve(np.eye(N) + b.T @ p @ b, b.T @ p @ a)
        p = np.eye(len(a)) + a.T @ p @ (a - b @ k)
    return k


def controller(path):
    """The controller as an ONNX file: 2 tanh(-K (state - goal) / 2)."""
    from onnx import TensorProto, helper, numpy_helper, save

    k = gains()
    w = np.concatenate([-k, k[:, :N]], axis=1).T / 2
    ends = lambda name, n: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, n])
    nodes = [helper.make_node("Concat", ["state", "goal"], ["x"], axis=1), helper.make_node("MatMul", ["x", "w"], ["h"]), helper.make_node("Tanh", ["h"], ["t"]), helper.make_node("Mul", ["t", "two"], ["action"])]
    held = [numpy_helper.from_array(w.astype("f"), "w"), numpy_helper.from_array(np.array(2, "f"), "two")]
    graph = helper.make_graph(nodes, "g", [ends("state", 2 * N + 2), ends("goal", N)], [ends("action", N)], held)
    save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9), path)


class Body:
    def __init__(self, steps="400"):
        self.steps = int(steps)
        self.a, self.b = dynamics()

    def roll(self, answer):
        x = np.zeros(2 * N + 2)
        for t in range(self.steps):
            goal = 0.25 * np.sin(np.arange(N) + STEP * t * (1 + np.arange(N) % 3)) * min(1, STEP * t)
            x = self.a @ x + self.b @ answer(np.concatenate([x, goal]))
            if not np.abs(x[[*range(N), 2 * N]]).max() < 1:
                return {"score": t, "completed": False}
        return {"score": self.steps, "completed": True, "tilt": float(x[2 * N])}
