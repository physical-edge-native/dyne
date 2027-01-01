"""How long ONNX Runtime takes for each role of a vision-language-action model that `dyne partition --roles-file` divides
(issue #561): the camera encoders, the global model and one step of the action computation.

    python -m dyne_export.role_times --model exported/pi0/model.onnx --roles roles.txt --inputs exported/pi0
        [--threads 1] [--repeat 5] [--max-weights-gib 3] [--expect FILE.pb]

The nodes are assigned as Dyne assigns them, by what they depend on: an encoder computes what depends on its camera's
picture alone, the action computation what depends on the inputs the file names for it, the global model the rest. Each role is
a model of its own, which gets what the roles before it computed, and runs alone, with ONNX Runtime's graph optimisations on
and `--threads` threads. A role with more than `--max-weights-gib` of weights is run as consecutive models, one in memory at a time; its time
is their sum. Making the sessions is not timed. Every role is run once before it is timed. `--expect`: a file with the model's first output
for the same inputs, to check that the roles together are the model.

Prints one line of JSON per role. Needs numpy, onnx and onnxruntime. Written by an AI assistant (Claude Code), 2026-12-31.
"""
import argparse
import json
import os
import time

NOTHING, SEVERAL, STEP = 'nothing', 'global model', 'action computation'


def read_roles(text):
    """The encoders as (name, input, first number, count), and the names of the action computation's inputs."""
    encoders, action = [], []
    for line in text.splitlines():
        words = line.split('#')[0].split()
        if words[:1] == ['encoder']:
            encoders.append((words[1], words[2], int(words[3]), int(words[4])))
        elif words[:1] == ['action']:
            action.append(words[1])
    return encoders, action


def join(labels):
    labels = {x for x in labels if x != NOTHING}
    if STEP in labels:
        return STEP
    return NOTHING if not labels else labels.pop() if len(labels) == 1 else SEVERAL


def assign(model, encoders, action, feeds):
    """The role of every node, by position, and the model with the shapes it asks for as constants."""
    import numpy as np
    from onnx import helper, numpy_helper, shape_inference
    from onnx.reference import ReferenceEvaluator

    inferred = shape_inference.infer_shapes(model, data_prop=True)
    dims = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*inferred.graph.value_info, *inferred.graph.input]}
    dims.update({t.name: list(t.dims) for t in model.graph.initializer})
    label = {t.name: NOTHING for t in model.graph.initializer}
    label.update({name: STEP if name in action else SEVERAL for name in feeds})
    pictures = {e[1] for e in encoders}
    constants = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer if t.data_location != t.EXTERNAL}
    roles = []
    for k, node in enumerate(model.graph.node):
        if node.op_type == 'Shape':
            value = np.array(dims[node.input[0]], dtype=np.int64)
            node = helper.make_node('Constant', [], list(node.output), name=node.name, value=numpy_helper.from_array(value))
            model.graph.node[k].CopyFrom(node)
        if node.op_type == 'Constant':
            constants[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)
        read = [label[i] for i in node.input if i and i not in pictures]
        if any(i in pictures for i in node.input):
            # which cameras: the numbers' positions go through the node in place of the numbers
            name = next(i for i in node.input if i in pictures)
            given = {i: constants[i] for i in node.input if i and i != name}
            given[name] = np.arange(feeds[name].size, dtype=np.int64).reshape(feeds[name].shape)
            taken = ReferenceEvaluator(node).run(None, given)
            of = {next((e[0] for e in encoders if e[1] == name and e[2] <= p < e[2] + e[3]), SEVERAL) for t in taken for p in (t.min(), t.max())}
            read += list(of)
        role = join(read)
        roles.append(role)
        label.update({o: role for o in node.output})
    return roles


class Piece:
    """Consecutive nodes of one role as a model of its own, beside the original so that its weights are found."""

    def __init__(self, model, folder, nodes, weights, producers, name):
        self.name, self.weights = name, weights
        # what depends on stored numbers only is computed by everyone who needs it
        need, own = list({i for n in nodes for i in n.input if i}), {id(n) for n in nodes}
        made, extra = {o for n in nodes for o in n.output}, []
        while need:
            i = need.pop()
            if i in producers and i not in made:
                n = producers[i]
                made |= set(n.output)
                extra.append(n)
                need += [x for x in n.input if x]
        order = {id(n): k for k, n in enumerate(model.graph.node)}
        self.nodes = sorted([*nodes, *extra], key=lambda n: order[id(n)])
        self.made = {o for n in self.nodes for o in n.output if o}
        self.read = {i for n in self.nodes for i in n.input if i} - self.made
        self.given = sorted(self.read - weights.keys())
        self.outputs = [o for n in self.nodes if id(n) in own for o in n.output if o]
        self.model, self.folder = model, folder

    def times(self, values, wanted, threads, repeat):
        import onnx
        import onnxruntime as ort
        from onnx import helper

        wanted = [o for o in self.outputs if o in wanted]
        graph = helper.make_graph(
            self.nodes, self.name,
            [helper.make_tensor_value_info(i, helper.np_dtype_to_tensor_dtype(values[i].dtype), values[i].shape) for i in self.given],
            [onnx.ValueInfoProto(name=o) for o in wanted], [self.weights[i] for i in sorted(self.read & self.weights.keys())])
        path = os.path.join(self.folder, f'role-{os.getpid()}.onnx')
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        try:
            onnx.save(helper.make_model(graph, opset_imports=self.model.opset_import, ir_version=self.model.ir_version), path)
            session = ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider'])
        finally:
            if os.path.exists(path):
                os.remove(path)
        feeds = {i: values[i] for i in self.given}
        out, seconds = session.run(wanted, feeds), []
        for _ in range(repeat):
            start = time.perf_counter()
            session.run(wanted, feeds)
            seconds.append(time.perf_counter() - start)
        values.update(zip(wanted, out))
        return seconds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--roles', required=True)
    p.add_argument('--inputs', required=True, help='a folder with input_<i>.pb')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--repeat', type=int, default=5)
    p.add_argument('--max-weights-gib', type=float, default=3)
    p.add_argument('--expect')
    a = p.parse_args()

    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    def tensor(path):
        t = onnx.TensorProto()
        with open(path, 'rb') as f:
            t.ParseFromString(f.read())
        return numpy_helper.to_array(t)

    model = onnx.load(a.model, load_external_data=False)
    with open(a.roles, encoding='utf-8') as f:
        encoders, action = read_roles(f.read())
    values = {v.name: tensor(os.path.join(a.inputs, f'input_{k}.pb')) for k, v in enumerate(model.graph.input)}
    roles = assign(model, encoders, action, values)
    weights = {t.name: t for t in model.graph.initializer}
    size = {n: int(np.prod(t.dims, dtype=np.int64)) * helper.tensor_dtype_to_np_dtype(t.data_type).itemsize for n, t in weights.items()}
    producers = {o: n for n, r in zip(model.graph.node, roles) if r == NOTHING for o in n.output if o}

    def stored(node):
        """The weights a node reads, also through nodes that only turn them round."""
        out, todo = set(), [i for i in node.input if i]
        while todo:
            i = todo.pop()
            if i in weights:
                out.add(i)
            elif i in producers:
                todo += [x for x in producers[i].input if x]
        return out

    pieces = []
    for role in [*(e[0] for e in encoders), SEVERAL, STEP]:
        nodes, held = [], set()
        for n in (n for n, r in zip(model.graph.node, roles) if r == role):
            new = stored(n)
            if nodes and sum(size[i] for i in held | new) > a.max_weights_gib * 2**30:
                pieces.append((role, held, Piece(model, os.path.dirname(os.path.abspath(a.model)), nodes, weights, producers, role)))
                nodes, held = [], set()
            nodes.append(n)
            held |= new
        pieces.append((role, held, Piece(model, os.path.dirname(os.path.abspath(a.model)), nodes, weights, producers, role)))
    outputs = [v.name for v in model.graph.output]
    result = {}
    for k, (role, held, piece) in enumerate(pieces):
        wanted = set(outputs).union(*(q.given for _, _, q in pieces[k + 1:]))
        seconds = piece.times(values, wanted, a.threads, a.repeat)
        r = result.setdefault(role, {'role': role, 'threads': a.threads, 'models': 0, 'weights_bytes': 0, 'seconds': [0.0] * a.repeat})
        r['models'] += 1
        r['weights_bytes'] += sum(size[i] for i in held)
        r['seconds'] = [x + y for x, y in zip(r['seconds'], seconds)]
    for r in result.values():
        print(json.dumps(r), flush=True)
    if a.expect:
        want, got = tensor(a.expect), values[outputs[0]]
        print(json.dumps({'largest_difference': float((np.abs(got - want) / (1 + np.abs(want))).max())}))


if __name__ == '__main__':
    main()
