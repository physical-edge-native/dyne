"""Two small stand-ins for a model of yours, for the documentation's "Modes" page (issue #478).

    python make_models.py OUT        (needs: pip install numpy onnx)

OUT/mesh.onnx, OUT/places.txt    a network of message passing over the vertices of a mesh, 3 rounds, whose weights can be
                                 kept in a conversion into a Structure-Native Model (--convert-mode inherit)
OUT/field.onnx, OUT/elements.txt, OUT/pairs.txt
                                 a network from a field of 8 x 8 points to the next one, and 256 recorded pairs of its
                                 inputs and outputs, for a conversion by training (--convert-mode train)

The weights are drawn from a seed: the models compute nothing useful, and no published weights are in them.
Written by an AI assistant (Claude Code), 2027-01-01.
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

WIDTH = 8


class Graph:
    """An ONNX graph under construction."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.nodes, self.constants = [], []

    def op(self, kind, inputs, **attributes):
        out = f"v{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, inputs, [out], **attributes))
        return out

    def constant(self, values, name=None):
        name = name or f"c{len(self.constants)}"
        self.constants.append(numpy_helper.from_array(np.asarray(values), name))
        return name

    def weights(self, shape, scale):
        return self.constant(self.rng.uniform(-scale, scale, shape).astype(np.float32))

    def network(self, x, n_in, n_out, norm=True):
        h = self.op("Add", [self.op("MatMul", [x, self.weights((n_in, WIDTH), 0.6)]), self.weights((WIDTH,), 0.3)])
        h = self.op("Mul", [h, self.op("Sigmoid", [h])])
        h = self.op("MatMul", [h, self.weights((WIDTH, n_out), 0.6)])
        if norm:
            h = self.op("LayerNormalization", [h, self.weights((n_out,), 1.0), self.weights((n_out,), 0.2)], axis=-1, epsilon=1e-5)
        return h

    def save(self, path, n_in, output, n_out):
        graph = helper.make_graph(
            self.nodes, "example", [helper.make_tensor_value_info("x", TensorProto.FLOAT, n_in)],
            [helper.make_tensor_value_info(output, TensorProto.FLOAT, n_out)], self.constants)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        onnx.save(model, path)


def mesh(side=13, step=4):
    """Vertices of a square mesh, those of a coarse mesh first, and the edges of both, in both directions."""
    points = [(x, y) for y in range(side) for x in range(side)]
    coarse = [p for p in points if p[0] % step == 0 and p[1] % step == 0]
    points = coarse + [p for p in points if p not in coarse]
    number = {p: i for i, p in enumerate(points)}
    edges = set()
    for far in (1, step):
        for (x, y) in (points if far == 1 else coarse):
            for q in ((x + far, y), (x, y + far)):
                if q in number:
                    edges |= {(number[x, y], number[q]), (number[q], number[x, y])}
    return points, len(coarse), sorted(edges)


def write_mesh(out):
    points, coarse, edges = mesh()
    n, a, b = len(points), *np.array(edges, dtype=np.int64).T
    g = Graph(1)
    g.constant(a, "from"), g.constant(b, "to"), g.constant(b.reshape(-1, 1), "at")
    zero = g.constant(np.zeros((n, WIDTH), np.float32))
    x = g.network("x", 4, WIDTH)
    e = g.network(g.weights((len(edges), 4), 1.0), 4, WIDTH)
    for _ in range(3):
        joined = g.op("Concat", [e, g.op("Gather", [x, "from"], axis=0), g.op("Gather", [x, "to"], axis=0)], axis=1)
        new = g.network(joined, 3 * WIDTH, WIDTH)
        total = g.op("ScatterND", [zero, "at", new], reduction="add")
        x = g.op("Add", [x, g.network(g.op("Concat", [x, total], axis=1), 2 * WIDTH, WIDTH)])
        e = g.op("Add", [e, new])
    g.save(os.path.join(out, "mesh.onnx"), [n, 4], g.network(x, WIDTH, 3, norm=False), [n, 3])
    with open(os.path.join(out, "places.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"place {i} {px} {py} 0\n" for i, (px, py) in enumerate(points))
    print(f"mesh.onnx: {n} vertices, the first {coarse} of them coarse, {len(edges)} edges")


def write_field(out, side=8, samples=256):
    """next = tanh(mean of a point and its neighbours) + a tenth of the whole field's mean."""
    n = side * side
    near = np.zeros((n, n), np.float32)
    for i in range(n):
        for j in range(n):
            near[i, j] = abs(i % side - j % side) + abs(i // side - j // side) <= 1
    near /= near.sum(0)
    g = Graph(2)
    local = g.op("Tanh", [g.op("MatMul", ["x", g.constant(near)])])
    whole = g.op("MatMul", ["x", g.constant(np.full((n, n), 0.1 / n, np.float32))])
    g.save(os.path.join(out, "field.onnx"), [1, n], g.op("Add", [local, whole]), [1, n])
    x = np.random.default_rng(3).uniform(-1, 1, (samples, n)).astype(np.float32)
    y = np.tanh(x @ near) + x @ np.full((n, n), 0.1 / n, np.float32)
    np.savetxt(os.path.join(out, "pairs.txt"), np.hstack([x, y]), fmt="%.9g")
    with open(os.path.join(out, "elements.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"input image 1 {side} {side} 1\noutput image 1 {side} {side} 1\n")
    print(f"field.onnx: {n} values in, {n} out; pairs.txt: {samples} recorded pairs")


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) == 2 else sys.exit(__doc__)
    os.makedirs(folder, exist_ok=True)
    write_mesh(folder)
    write_field(folder)
