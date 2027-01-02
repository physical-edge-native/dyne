"""A small message-passing model of the heat equation, trained here, to try `dyne replace` on a model that keeps its weights (issue #606).

    python scripts/kept_solver_trial.py OUT [--rounds 2] [--steps 4000]

Needs torch and onnx. Writes into OUT: model.onnx, places.txt, heat.toml (the solver), values.txt (which number of the model is which value of
the solver), data.npy (fields of other seeds than the training's, with the right answers) and devices.yaml. Then:

    dyne partition OUT/model.onnx --ai-mode structure-native --convert-mode inherit --places-file OUT/places.txt --representatives 12 \\
        --devices OUT/devices.yaml --rate-hz 1 -o OUT/out
    dyne replace OUT/out --part 1 --solver OUT/heat.toml --values OUT/values.txt --data OUT/data.npy
    dyne run OUT/out --verify-single

The grid has 16 x 12 places. The first 12 vertices are every fourth place in both directions, with edges between them besides the grid's: these are
the edges of the global model. The network reads temperatures as (T - 300) / 10 and gives the change of one step over SCALE. No weights are kept in
the repository: this file makes them again (the same numbers only with the same version of torch).
Written by an AI assistant (Claude Code), 2027-01-01."""
import argparse
import os

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

NX, NY, SPACING, SHARE = 16, 12, 0.1, 0.2
SCALE = 0.02  # the output is the change of (T - 300) / 10 over this


def vertices():
    coarse = [(x, y) for y in range(1, NY, 4) for x in range(1, NX, 4)]
    return coarse + [(x, y) for y in range(NY) for x in range(NX) if (x, y) not in coarse]


def edges(at):
    number = {p: k for k, p in enumerate(at)}
    out = []
    for (x, y), to in number.items():
        for step in (1, 4):
            for dx, dy in ((-step, 0), (step, 0), (0, -step), (0, step)):
                other = number.get((x + dx, y + dy))
                if other is not None and (step == 1 or (to < 12 and other < 12)):
                    out.append((other, to, dx / 4, dy / 4))
    return out


def fields(rng, count):
    """Smooth fields of random bumps with a little noise, in the order of the grid."""
    y, x = np.mgrid[0:NY, 0:NX]
    out = np.zeros((count, NY, NX))
    for f in out:
        for _ in range(4):
            cx, cy, w, a = rng.uniform(0, NX), rng.uniform(0, NY), rng.uniform(1.5, 4), rng.uniform(-1, 1)
            f += a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * w * w))
        f += 0.02 * rng.standard_normal(f.shape)
    return out


def change(u):
    """One explicit step of the heat equation with insulated edges, less the field before it."""
    p = np.pad(u, ((0, 0), (1, 1), (1, 1)), mode="edge")
    return SHARE * (p[:, 1:-1, 2:] + p[:, 1:-1, :-2] + p[:, 2:, 1:-1] + p[:, :-2, 1:-1] - 4 * u)


class Net(torch.nn.Module):
    def __init__(self, width, rounds, edge_list):
        super().__init__()
        mlp = lambda a, b: torch.nn.Sequential(torch.nn.Linear(a, width), torch.nn.Tanh(), torch.nn.Linear(width, b))
        self.encode, self.decode = mlp(1, width), mlp(width, 1)
        self.message = torch.nn.ModuleList(mlp(2 * width + 2, width) for _ in range(rounds))
        self.update = torch.nn.ModuleList(mlp(2 * width, width) for _ in range(rounds))
        self.source = torch.tensor([e[0] for e in edge_list])
        self.to = torch.tensor([e[1] for e in edge_list])
        self.where = torch.tensor([e[2:] for e in edge_list], dtype=torch.float32)

    def forward(self, x):
        h = self.encode(x)
        for message, update in zip(self.message, self.update):
            w = self.where.expand(len(x), -1, -1)
            m = message(torch.cat([h[:, self.source], h[:, self.to], w], 2))
            s = torch.zeros_like(h).index_add(1, self.to, m)
            h = h + update(torch.cat([h, s], 2))
        return self.decode(h)


def to_onnx(net, n, path):
    nodes, constants = [], []

    def constant(a):
        constants.append(numpy_helper.from_array(a, f"c{len(constants)}"))
        return constants[-1].name

    def op(kind, *inputs, **attrs):
        nodes.append(helper.make_node(kind, list(inputs), [f"v{len(nodes)}"], **attrs))
        return nodes[-1].output[0]

    def mlp(seq, x):
        for layer in seq:
            if isinstance(layer, torch.nn.Tanh):
                x = op("Tanh", x)
            else:
                x = op("MatMul", x, constant(layer.weight.detach().numpy().T.copy()))
                x = op("Add", x, constant(layer.bias.detach().numpy()))
        return x

    width = net.encode[0].out_features
    source, to, at = constant(net.source.numpy()), constant(net.to.numpy()), constant(net.to.numpy()[:, None])
    where, zeros = constant(net.where.numpy()), constant(np.zeros((n, width), np.float32))
    h = mlp(net.encode, "x")
    for message, update in zip(net.message, net.update):
        m = mlp(message, op("Concat", op("Gather", h, source, axis=0), op("Gather", h, to, axis=0), where, axis=1))
        s = op("ScatterND", zeros, at, m, reduction="add")
        h = op("Add", h, mlp(update, op("Concat", h, s, axis=1)))
    y = mlp(net.decode, h)
    value = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [n, 1])
    graph = helper.make_graph(nodes, "heat", [value("x")], [value(y)], constants)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8), path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--steps", type=int, default=4000)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(1)  # (the arrays are small: more threads only wait for each other)
    at = vertices()
    order = np.array([y * NX + x for x, y in at])
    flat = lambda f: f.reshape(len(f), -1)[:, order]
    net = Net(16, a.rounds, edges(at))
    rng = np.random.default_rng(1)
    best = torch.optim.Adam(net.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(best, max(a.steps, 1))
    tensor = lambda f: torch.tensor(flat(f)[..., None], dtype=torch.float32)
    for step in range(a.steps):
        u = fields(rng, 16)
        loss = ((net(tensor(u)) - tensor(change(u) / SCALE)) ** 2).mean()
        best.zero_grad()
        loss.backward()
        best.step()
        plan.step()
        if step % 1000 == 0 or step == a.steps - 1:
            print(f"step {step}: loss {loss.item():.5f}")
    u = fields(np.random.default_rng(2), 64)
    np.save(os.path.join(a.out, "data.npy"), np.ascontiguousarray(np.concatenate([flat(u), flat(change(u) / SCALE)], 1), np.float32))
    to_onnx(net, NX * NY, os.path.join(a.out, "model.onnx"))

    def write(name, text):
        with open(os.path.join(a.out, name), "w", newline="\n") as f:
            f.write(text)

    write("places.txt", "".join(f"place {k} {x * SPACING:.10g} {y * SPACING:.10g} 0\n" for k, (x, y) in enumerate(at)))
    write("heat.toml", f"[problem]\nkind = \"heat\"\ngrid = [{NX}, {NY}]\nspacing = {SPACING}\ndt = {SHARE * SPACING**2:.10g}\nsteps = 1\n\n[coefficients]\nalpha = 1\n")
    write("values.txt", f"# the solver's value is a temperature: 10 x + 300\ninput 0 0 0 10 300\n# and the output is its change over {SCALE} x 10\noutput 0 0 0 {SCALE * 10} change\n")
    ids = ["a", "b", "c", "d"]
    write("devices.yaml", "networks:\n  - {id: lan, kind: wired, devices: [a, b, c, d]}\ndevices:\n" + "".join(f"  - {{id: {i}, class: cpu}}\n" for i in ids))


if __name__ == "__main__":
    main()
