"""How long Dyne's operators take against ONNX Runtime's, one operator at a time, on one thread (issue #623).

    python -m dyne_export.operator_times --out DIR [--bin target/release/examples/operator_times] [--repeat 3]
        [--only NAME,NAME] [--models-only] [--bits]

Writes small ONNX models whose operators and proportions are those of a vision-language-action model (attention over 256
tokens, a picture encoder's first convolution), each in 32 bits with inputs and weights from a fixed seed: nothing is
fetched. One model is a whole transformer layer; the others hold one operator each, or a few that exporters always write
together. Every model is run by Dyne (`cargo build --release -p dyne-split --example operator_times`) and by ONNX Runtime with its
graph optimisations on. Reading a model is not counted. The time is the shortest of `--repeat` runs. The last column is the
largest `|dyne - ort| / (1 + |ort|)`.

With `--bits` ONNX Runtime is not run and no time is printed, only one SHA-256 over the results of all models. It must be the
same on every system and after every change of an operator's code (CI step 130).

Needs numpy, onnx and onnxruntime. Written by an AI assistant (Claude Code), 2027-01-01.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time

import numpy as np

TOKENS, WIDTH, HEADS, HIDDEN = 256, 512, 8, 2048


class Graph:
    """One model under construction."""

    def __init__(self, seed):
        self.random = np.random.RandomState(seed)
        self.nodes, self.weights, self.inputs, self.feeds = [], [], [], []

    def numbers(self, *dims, low=-1.0, high=1.0):
        # random_sample is the same on every system; a normal distribution would go through its logarithm
        return (low + (high - low) * self.random.random_sample(dims)).astype(np.float32)

    def input(self, array):
        from onnx import helper
        name = f'x{len(self.inputs)}'
        self.inputs.append(helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(array.dtype), array.shape))
        self.feeds.append(array)
        return name

    def weight(self, array):
        from onnx import numpy_helper
        name = f'w{len(self.weights)}'
        self.weights.append(numpy_helper.from_array(np.asarray(array), name))
        return name

    def op(self, kind, *inputs, **attributes):
        from onnx import helper
        name = f'{kind}_{len(self.nodes)}'
        self.nodes.append(helper.make_node(kind, list(inputs), [name], name=name, **attributes))
        return name

    def save(self, folder, output):
        import onnx
        from onnx import helper, numpy_helper
        os.makedirs(folder, exist_ok=True)
        out = helper.make_tensor_value_info(output, onnx.TensorProto.FLOAT, None)
        graph = helper.make_graph(self.nodes, 'times', self.inputs, [out], self.weights)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
        model = onnx.shape_inference.infer_shapes(model)
        onnx.save(model, os.path.join(folder, 'model.onnx'))
        for k, array in enumerate(self.feeds):
            with open(os.path.join(folder, f'input_{k}.pb'), 'wb') as f:
                f.write(numpy_helper.from_array(array).SerializeToString())


def norm(g, x):
    return g.op('LayerNormalization', x, g.weight(g.numbers(WIDTH, low=0.5, high=1.5)), g.weight(g.numbers(WIDTH)), axis=-1)


def dense(g, x, a, b):
    return g.op('Add', g.op('MatMul', x, g.weight(g.numbers(a, b) * np.float32(0.05))), g.weight(g.numbers(b)))


def gelu(g, x):
    half, one, root = (g.weight(np.float32(v)) for v in (0.5, 1.0, 1.4142135))
    return g.op('Mul', g.op('Mul', x, g.op('Add', g.op('Erf', g.op('Div', x, root)), one)), half)


def attention(g, x):
    def split(y, order):
        return g.op('Transpose', g.op('Reshape', y, g.weight(np.array([1, TOKENS, HEADS, WIDTH // HEADS], np.int64))), perm=order)
    q, k, v = (split(dense(g, x, WIDTH, WIDTH), order) for order in ([0, 2, 1, 3], [0, 2, 3, 1], [0, 2, 1, 3]))
    p = g.op('Softmax', g.op('Div', g.op('MatMul', q, k), g.weight(np.float32(8.0))), axis=-1)
    y = g.op('Reshape', g.op('Transpose', g.op('MatMul', p, v), perm=[0, 2, 1, 3]), g.weight(np.array([1, TOKENS, WIDTH], np.int64)))
    return dense(g, y, WIDTH, WIDTH)


def models():
    """(name, what it is, function of a Graph that returns the output's name)."""
    row, head = (1, TOKENS, WIDTH), (1, HEADS, TOKENS, WIDTH // HEADS)
    wide = (1, TOKENS, HIDDEN)

    def layer(g):
        x = g.input(g.numbers(*row))
        x = g.op('Add', x, attention(g, norm(g, x)))
        return g.op('Add', x, dense(g, gelu(g, dense(g, norm(g, x), WIDTH, HIDDEN)), HIDDEN, WIDTH))

    def one(kind, *shapes, low=-1.0, high=1.0, **attributes):
        return lambda g: g.op(kind, *(g.input(g.numbers(*s, low=low, high=high)) for s in shapes), **attributes)

    return [
        ('layer', f'a transformer layer, {TOKENS} tokens of {WIDTH}', layer),
        ('matmul-weight', f'{TOKENS}x{WIDTH} by a stored {WIDTH}x{HIDDEN}',
         lambda g: g.op('MatMul', g.input(g.numbers(*row)), g.weight(g.numbers(WIDTH, HIDDEN)))),
        ('matmul-one-token', f'1x{WIDTH} by a stored {WIDTH}x{HIDDEN}',
         lambda g: g.op('MatMul', g.input(g.numbers(1, 1, WIDTH)), g.weight(g.numbers(WIDTH, HIDDEN)))),
        ('matmul-heads', f'{HEADS} times {TOKENS}x{WIDTH // HEADS} by {WIDTH // HEADS}x{TOKENS}', one('MatMul', head, (1, HEADS, WIDTH // HEADS, TOKENS))),
        ('matmul-transposed', 'the same, the right side through a Transpose',
         lambda g: g.op('MatMul', g.input(g.numbers(*head)), g.op('Transpose', g.input(g.numbers(*head)), perm=[0, 1, 3, 2]))),
        ('conv-patches', '3x224x224, 512 kernels of 14x14, stride 14',
         lambda g: g.op('Conv', g.input(g.numbers(1, 3, 224, 224)), g.weight(g.numbers(512, 3, 14, 14)), g.weight(g.numbers(512)), kernel_shape=[14, 14], strides=[14, 14])),
        ('conv-3x3', '64x56x56, 64 kernels of 3x3',
         lambda g: g.op('Conv', g.input(g.numbers(1, 64, 56, 56)), g.weight(g.numbers(64, 64, 3, 3)), g.weight(g.numbers(64)), kernel_shape=[3, 3], pads=[1, 1, 1, 1])),
        ('softmax', f'{HEADS}x{TOKENS}x{TOKENS}, last axis', one('Softmax', (1, HEADS, TOKENS, TOKENS), low=-4.0, high=4.0, axis=-1)),
        ('layernorm', f'{TOKENS}x{WIDTH}', lambda g: norm(g, g.input(g.numbers(*row)))),
        ('gelu', f'{TOKENS}x{HIDDEN}, as Erf', lambda g: gelu(g, g.input(g.numbers(*wide, low=-3.0, high=3.0)))),
        ('tanh', f'{TOKENS}x{HIDDEN}', one('Tanh', wide, low=-3.0, high=3.0)),
        ('sigmoid', f'{TOKENS}x{HIDDEN}', one('Sigmoid', wide, low=-3.0, high=3.0)),
        ('exp', f'{TOKENS}x{HIDDEN}', one('Exp', wide, low=-3.0, high=3.0)),
        ('sqrt', f'{TOKENS}x{HIDDEN}', one('Sqrt', wide, low=0.0)),
        ('add', f'{TOKENS}x{HIDDEN}', one('Add', wide, wide)),
        ('mul-row', f'{TOKENS}x{HIDDEN} by {HIDDEN}', one('Mul', wide, (HIDDEN,))),
        ('add-column', f'{TOKENS}x{HIDDEN} and {TOKENS}x1', one('Add', wide, (TOKENS, 1))),
        ('reduce-mean', f'{TOKENS}x{HIDDEN}, last axis', one('ReduceMean', wide, axes=[-1])),
        ('transpose-add', f'{HEADS}x{TOKENS}x{WIDTH // HEADS}, heads and tokens exchanged, and a sum',
         lambda g: g.op('Add', g.op('Transpose', g.input(g.numbers(*head)), perm=[0, 2, 1, 3]), g.input(g.numbers(1, TOKENS, HEADS, WIDTH // HEADS)))),
        ('gather', f'{TOKENS} rows of 4096x{WIDTH}',
         lambda g: g.op('Gather', g.weight(g.numbers(4096, WIDTH)), g.input(g.random.randint(0, 4096, TOKENS).astype(np.int64)), axis=0)),
    ]


def run_ort(folder, repeat):
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(os.path.join(folder, 'model.onnx'), options, providers=['CPUExecutionProvider'])
    from onnx import TensorProto, numpy_helper
    feeds = {}
    for k, value in enumerate(session.get_inputs()):
        with open(os.path.join(folder, f'input_{k}.pb'), 'rb') as f:
            feeds[value.name] = numpy_helper.to_array(TensorProto.FromString(f.read()))
    best = float('inf')
    session.run(None, feeds)
    for _ in range(repeat):
        start = time.perf_counter()
        out = session.run(None, feeds)
        best = min(best, time.perf_counter() - start)
    return best, out[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--bin', default=os.path.join('target', 'release', 'examples', 'operator_times'))
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--only', default='')
    p.add_argument('--models-only', action='store_true')
    p.add_argument('--bits', action='store_true')
    a = p.parse_args()
    chosen = [m for m in models() if not a.only or m[0] in a.only.split(',')]
    for seed, (name, _, build) in enumerate(models()):
        if any(name == m[0] for m in chosen):
            g = Graph(seed)
            g.save(os.path.join(a.out, name), build(g))
    if a.models_only:
        return
    if a.bits:
        a.repeat = 1
    lines = subprocess.run([a.bin, a.out, '--repeat', str(a.repeat)], check=True, capture_output=True, text=True).stdout.splitlines()
    dyne = {r['model']: r for r in map(json.loads, lines)}
    if a.bits:
        both = ''.join(f"{name} {dyne[name]['sha256']}\n" for name, _, _ in chosen)
        print(f'{len(chosen)} models, sha256 {hashlib.sha256(both.encode()).hexdigest()}')
        return
    print('| model | what | Dyne [ms] | ONNX Runtime [ms] | Dyne / ONNX Runtime | largest difference |\n|---|---|---:|---:|---:|---:|')
    for name, what, _ in chosen:
        seconds, out = run_ort(os.path.join(a.out, name), a.repeat)
        got = np.fromfile(os.path.join(a.out, name, 'dyne.bin'), dtype='<f8').reshape(out.shape)
        worst = float(np.max(np.abs(got - out) / (1 + np.abs(out))))
        mine = dyne[name]['seconds']
        print(f'| {name} | {what} | {mine * 1e3:.2f} | {seconds * 1e3:.2f} | {mine / seconds:.1f} | {worst:.1e} |')


if __name__ == '__main__':
    main()
