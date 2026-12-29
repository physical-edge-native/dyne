"""What the export scripts share: fixed shapes, weights in a separate file, the operator count, the check
against the original and the record (issue #561).

Only calls to the `onnx` package and ONNX Runtime. Written by an AI assistant (Claude Code), 2026-12-28.
"""
import collections
import hashlib
import json
import os
import sys

from . import parameters as learned
from . import reference

#: The name of the file that holds the weights, next to model.onnx.
WEIGHTS_FILE = 'model.onnx.data'


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for piece in iter(lambda: f.read(1 << 20), b''):
            h.update(piece)
    return h.hexdigest()


def fix_input_shapes(model, shapes):
    """Sets the shape of every input named in `shapes` ({name: [d0, d1, ...]}), in place. An input that keeps an
    open dimension afterwards is an error: Dyne plans for fixed shapes."""
    initializers = {t.name for t in model.graph.initializer}
    for value in model.graph.input:
        if value.name in initializers:
            continue
        dims = value.type.tensor_type.shape.dim
        if value.name in shapes:
            want = list(shapes[value.name])
            if len(want) != len(dims):
                raise ValueError(f'input {value.name} has {len(dims)} dimensions and {want} was given')
            for d, v in zip(dims, want):
                d.Clear()
                d.dim_value = int(v)
        if any(not d.HasField('dim_value') for d in dims):
            raise ValueError(f'input {value.name} keeps an open dimension; give its shape')
    # the shapes written for values inside the graph and for the outputs belonged to the open shape
    del model.graph.value_info[:]
    for value in model.graph.output:
        for d in value.type.tensor_type.shape.dim:
            if not d.HasField('dim_value'):
                d.Clear()
    return model


def input_shapes(model):
    initializers = {t.name for t in model.graph.initializer}
    return {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in model.graph.input if v.name not in initializers}


def widen_float16(model):
    """Widens 16-bit floating-point initializers to 32 bits, in place, and returns how many were widened. This
    is enough for a model whose graph already computes in 32 bits and only stores some weights in 16; a model
    that computes in 16 bits is widened in its own framework before the export (`model.float()` in PyTorch)."""
    import numpy as np
    from onnx import TensorProto, numpy_helper

    widened = 0
    for k, t in enumerate(model.graph.initializer):
        if t.data_type == TensorProto.FLOAT16:
            model.graph.initializer[k].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name))
            widened += 1
    return widened


def float16_left(model):
    """The names of what is still 16-bit floating point: initializers, inputs, outputs, Cast targets."""
    from onnx import TensorProto

    left = [t.name for t in model.graph.initializer if t.data_type == TensorProto.FLOAT16]
    left += [v.name for v in list(model.graph.input) + list(model.graph.output) if v.type.tensor_type.elem_type == TensorProto.FLOAT16]
    for node in model.graph.node:
        if node.op_type == 'Cast' and any(a.name == 'to' and a.i == TensorProto.FLOAT16 for a in node.attribute):
            left.append(node.name or node.output[0])
    return left


def save_with_external_weights(model, out_dir):
    """Writes out_dir/model.onnx with every tensor of 1 KiB or more in out_dir/model.onnx.data. Returns the two
    paths."""
    import onnx
    from onnx import numpy_helper

    # only raw bytes can go to a separate file: a tensor stored as a list of numbers is rewritten as raw bytes
    for k, t in enumerate(model.graph.initializer):
        if not t.HasField('raw_data') and t.data_location != onnx.TensorProto.EXTERNAL and t.data_type != onnx.TensorProto.STRING:
            model.graph.initializer[k].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t), t.name))
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, 'model.onnx')
    data_path = os.path.join(out_dir, WEIGHTS_FILE)
    for path in (model_path, data_path):
        if os.path.exists(path):
            os.remove(path)  # the onnx package appends to an existing data file
    onnx.save(model, model_path, save_as_external_data=True, all_tensors_to_one_file=True, location=WEIGHTS_FILE, size_threshold=1024, convert_attribute=False)
    return model_path, data_path


def count_operators(model):
    """{operator: occurrences} over the graph, its subgraphs (bodies of If, Loop, Scan) and the model's local
    functions. An operator outside the default domain is written `domain::Op`."""
    import onnx

    counts = collections.Counter()

    def walk(nodes):
        for node in nodes:
            counts[(node.domain + '::' if node.domain not in ('', 'ai.onnx') else '') + node.op_type] += 1
            for a in node.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g.node)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for g in a.graphs:
                        walk(g.node)

    walk(model.graph.node)
    for f in model.functions:
        walk(f.node)
    return dict(sorted(counts.items()))


def opsets(model):
    return {(o.domain or 'ai.onnx'): o.version for o in model.opset_import}


def open_session(model_path):
    """ONNX Runtime as the reference is made: CPU, graph optimisations off, one thread (with more, ONNX Runtime 1.29.0
    loses terms of a `ScatterND` with a reduction: `reference.threads_for`)."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model_path, sess_options=options, providers=['CPUExecutionProvider'])


def run_onnx(model_path, feeds):
    """The model's outputs from [`open_session`]. `feeds` is {input name: numpy array}."""
    return open_session(model_path).run(None, feeds)


def run_onnx_in_pieces(model_path, feeds, piece_bytes):
    """`run_onnx` for a model whose weights ONNX Runtime cannot hold at one time: the nodes, in the order of
    the file, are cut into pieces that read at most `piece_bytes` of weights each (one node alone may read
    more), and each piece is a model that gets the values computed before it. With graph optimisations off
    every node is computed as in the whole model. Returns the outputs and the number of pieces."""
    import numpy as np
    import onnx
    from onnx import helper

    model = onnx.load(model_path, load_external_data=False)
    weights = {t.name: t for t in model.graph.initializer}
    size = {n: int(np.prod(t.dims, dtype=np.int64)) * helper.tensor_dtype_to_np_dtype(t.data_type).itemsize for n, t in weights.items()}
    pieces, names, total = [[]], set(), 0
    for node in model.graph.node:
        if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in node.attribute):
            raise ValueError(f'node {node.name}: a model with subgraphs is not run in pieces')
        new = {i for i in node.input if i in weights} - names
        if new and pieces[-1] and total + sum(size[i] for i in new) > piece_bytes:
            pieces.append([])
            names, total, new = set(), 0, {i for i in node.input if i in weights}
        pieces[-1].append(node)
        names |= new
        total += sum(size[i] for i in new)
    outputs = [v.name for v in model.graph.output]
    last = {i: k for k, piece in enumerate(pieces) for node in piece for i in node.input}
    last.update({name: len(pieces) for name in outputs})
    values = dict(feeds)
    # next to the model, so that the references to the weights' file hold
    path = os.path.join(os.path.dirname(os.path.abspath(model_path)), f'piece-{os.getpid()}.onnx')
    try:
        for k, piece in enumerate(pieces):
            made = [o for node in piece for o in node.output if o]
            read = {i for node in piece for i in node.input if i}
            given = sorted(read & values.keys())
            wanted = [o for o in made if last.get(o, -1) > k]
            graph = helper.make_graph(
                piece, f'piece {k}',
                [helper.make_tensor_value_info(i, helper.np_dtype_to_tensor_dtype(values[i].dtype), values[i].shape) for i in given],
                [onnx.ValueInfoProto(name=o) for o in wanted],
                [weights[i] for i in sorted(read & weights.keys())])
            onnx.save(helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version), path)
            if wanted:
                values.update(zip(wanted, run_onnx(path, {i: values[i] for i in given})))
            values = {n: v for n, v in values.items() if last.get(n, -1) > k}
    finally:
        if os.path.exists(path):
            os.remove(path)
    return [values[o] for o in outputs], len(pieces)


def seeded_feeds(model, seed=1, int_ranges=None):
    """One input per model input from a seed: standard normal for floating point, uniform whole numbers in
    `int_ranges[name]` (default 0, 2) for integers. The shapes must be fixed."""
    import numpy as np
    from onnx import TensorProto, helper

    rng = np.random.default_rng(seed)
    feeds = {}
    initializers = {t.name for t in model.graph.initializer}
    for v in model.graph.input:
        if v.name in initializers:
            continue
        shape = [d.dim_value for d in v.type.tensor_type.shape.dim]
        dtype = helper.tensor_dtype_to_np_dtype(v.type.tensor_type.elem_type)
        if v.type.tensor_type.elem_type in (TensorProto.INT64, TensorProto.INT32):
            low, high = (int_ranges or {}).get(v.name, (0, 2))
            feeds[v.name] = rng.integers(low, high, size=shape, dtype=dtype)
        else:
            feeds[v.name] = rng.standard_normal(size=shape).astype(dtype)
    return feeds


def check_and_record(out_dir, name, source, version, expected, feeds, original_framework, notes=(), skip_check=False, piece_bytes=None, parameters=None):
    """Step 4 of an export: runs out_dir/model.onnx in ONNX Runtime on `feeds`, compares every output with
    `expected` (the original framework's outputs on the same input, a list of arrays) by the rule of
    `dyne_export.reference`, and writes out_dir/export.json, the inputs and the expected outputs. Returns the
    record; `record['check']['passed']` says whether every output is within the rule. The ONNX Runtime version
    must be the fixed one unless the environment variable DYNE_EXPORT_ANY_ORT is set.

    `skip_check`: the exported model is not run (for a model ONNX Runtime cannot load in this computer's
    memory). The inputs and the expected outputs are still written, so that the comparison can be made on
    another computer with `python -m dyne_export.reference`; the record then says `passed: null` and the
    export counts as not checked. `piece_bytes`: the model is run in pieces (`run_onnx_in_pieces`) with at
    most this many bytes of weights at a time, and the record says so. `parameters`: what
    `dyne_export.parameters` says of the list of parameters it wrote."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    if ort.__version__ != reference.ORT_VERSION and not os.environ.get('DYNE_EXPORT_ANY_ORT'):
        sys.exit(f'onnxruntime {ort.__version__} is installed and the check is made with {reference.ORT_VERSION} '
                 f'(pip install onnxruntime=={reference.ORT_VERSION}, or set DYNE_EXPORT_ANY_ORT=1)')
    model_path = os.path.join(out_dir, 'model.onnx')
    data_path = os.path.join(out_dir, WEIGHTS_FILE)
    notes = list(notes)
    if skip_check:
        got = [None] * len(expected)
    elif piece_bytes:
        got, count = run_onnx_in_pieces(model_path, feeds, piece_bytes)
        notes.append(f'checked in {count} pieces, one after another, each with at most {piece_bytes} bytes of weights (or one node)')
    else:
        got = run_onnx(model_path, feeds)
    if len(got) != len(expected):
        raise ValueError(f'the exported model has {len(got)} outputs and {len(expected)} expected values were given')
    worst, passed = [], None if skip_check else True
    for k, (g, e) in enumerate(zip(got, expected)):
        if not skip_check:
            ok, w = reference.within(g, e, reference.MODEL_FACTOR)
            passed &= ok
            worst.append(w)
        reference.save_tensor(os.path.join(out_dir, f'expected_output_{k}.pb'), np.asarray(e))
    for k, (input_name, value) in enumerate(feeds.items()):
        reference.save_tensor(os.path.join(out_dir, f'input_{k}.pb'), value, input_name)
    model = onnx.load(model_path, load_external_data=False)
    left = float16_left(model)
    record = {
        'name': name,
        'source': source,
        'version': version,
        'model_sha256': sha256_file(model_path),
        'model_bytes': os.path.getsize(model_path),
        'weights_file': WEIGHTS_FILE if os.path.exists(data_path) else None,
        'weights_sha256': sha256_file(data_path) if os.path.exists(data_path) else None,
        'weights_bytes': os.path.getsize(data_path) if os.path.exists(data_path) else 0,
        'opset': opsets(model),
        'inputs': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in feeds.items()},
        'outputs': [{'shape': list(np.asarray(e).shape), 'dtype': str(np.asarray(e).dtype)} for e in expected],
        'nodes': sum(count_operators(model).values()),
        'operators': count_operators(model),
        'float16_left': left,
        'check': {
            'against': original_framework,
            'rule': f'|got - expected| <= {reference.MODEL_FACTOR:g} * (1 + |expected|)',
            'worst': worst,
            'passed': None if passed is None else bool(passed),
            'onnxruntime': ort.__version__,
            'providers': ['CPUExecutionProvider'],
            'graph_optimization_level': 'ORT_DISABLE_ALL',
        },
        'tools': {'onnx': onnx.__version__, 'numpy': np.__version__, 'python': '.'.join(str(v) for v in sys.version_info[:3])},
        'notes': list(notes),
    }
    if parameters is not None:
        record['parameters'] = parameters
    with open(os.path.join(out_dir, 'export.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write('\n')
    return record


def report(record):
    """Prints the record's main lines and returns the exit status: 0 if the check passed, 1 if it failed or
    16-bit values are left, 2 if the check was skipped."""
    print(f"{record['name']} ({record['version']}): model.onnx {record['model_bytes']} bytes, sha256 {record['model_sha256']}")
    print(f"  weights {record['weights_bytes']} bytes in {record['weights_file']}; opset {record['opset']}; inputs "
          + ', '.join(f"{k} {v['shape']}" for k, v in record['inputs'].items()))
    print(f"  {record['nodes']} nodes: " + ', '.join(f'{k} {v}' for k, v in record['operators'].items()))
    if 'parameters' in record:
        print(learned.line(record['parameters']))
    c = record['check']
    if c['passed'] is None:
        print(f"  NOT CHECKED: the exported model was not run in ONNX Runtime; compare on another computer against {c['against']}")
        return 2
    print(f"  onnxruntime {c['onnxruntime']} against {c['against']}: worst |got - expected| / (1 + |expected|) = "
          f"{max(c['worst']):.3e}: {'PASS' if c['passed'] else 'FAIL'}")
    if record['float16_left']:
        print(f"  still 16-bit: {record['float16_left'][:5]}")
    return 0 if c['passed'] and not record['float16_left'] else 1
