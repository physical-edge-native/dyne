"""Which stored numbers of an exported model were learned (issue #561).

An ONNX file does not say which of its initializers are parameters of the original model and which are something else
that was stored: positions, features of a mesh, start values of sums, statistics. The export scripts write the names of
the parameters to `parameters.txt` beside `model.onnx`, one name a line, and `dyne train` and `dyne partition --task train`
take the file with `--parameters`: only those tensors are trained.

An initializer is a parameter if it has the name of one, or its bytes. Exporters rename a matrix that they store turned
round, so a matrix is also compared turned round. A tensor whose numbers are all the same is not compared by its bytes:
a bias of zeros and a start value of zeros are the same bytes. The mean and the variance of a `BatchNormalization` are
never parameters.

For a model that is exported already, from the original's weights as a `.npz` or a `.safetensors` file:

    python -m dyne_export.parameters --model exported/graphcast/model.onnx --originals checkpoint.npz --prefix params:

Only the `onnx` package and numpy. Written by an AI assistant (Claude Code),
2026-12-29.
"""
import argparse
import collections
import hashlib
import json
import os
import sys

#: The name of the file with the names, next to model.onnx.
FILE = 'parameters.txt'


def _floating(model):
    """The floating-point initializers that nodes may train: without the statistics of normalisations."""
    from onnx import TensorProto

    statistics = {n.input[i] for n in model.graph.node if n.op_type == 'BatchNormalization' for i in (3, 4)}
    return [t for t in model.graph.initializer if t.data_type in (TensorProto.FLOAT, TensorProto.DOUBLE) and t.name not in statistics]


def _size(dims):
    size = 1
    for d in dims:
        size *= int(d)
    return size


def _digest(array):
    import numpy as np

    return hashlib.sha256(memoryview(np.ascontiguousarray(array).reshape(-1)).cast('B')).digest()


def _array(t, folder):
    """The numbers of an initializer, also from the file beside the model. (The `onnx` package refuses a file with several
    hard links, which the output directories of `dyne partition` make.)"""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    if t.data_location != TensorProto.EXTERNAL:
        return numpy_helper.to_array(t)
    at = {e.key: e.value for e in t.external_data}
    folder = os.path.abspath(folder)
    path = os.path.normpath(os.path.join(folder, at['location']))
    if os.path.commonpath([folder, path]) != folder:
        raise ValueError(f'{t.name}: the weights are in {at["location"]}, outside the model\'s directory')
    return np.fromfile(path, dtype=helper.tensor_dtype_to_np_dtype(t.data_type), count=_size(t.dims), offset=int(at.get('offset', 0))).reshape(tuple(t.dims))


def names_of(model, folder, originals):
    """`(names, missing, unclear, shared)`: the initializers of `model` (its weights in `folder`) that are parameters, in the
    order of the file; the originals found nowhere in it; and the initializers that are not told apart by their bytes, all
    their numbers being the same, although a parameter of that size is missing; the originals for which a parameter with another name stands, since they
    had the same numbers when the model was exported (trained, they stay equal). `originals`: pairs of a name and an array,
    looked at one at a time."""
    import numpy as np

    stored = _floating(model)
    by_name = {t.name: t for t in stored}
    learned, found, rest = set(), set(), []
    for name, array in originals:
        t = by_name.get(name)
        if t is not None and _size(t.dims) == _size(array.shape):
            learned.add(name)
            found.add(name)
        else:
            rest.append((name, array))
    others = [t for t in stored if t.name not in learned]
    wanted = {_size(a.shape) for _, a in rest}
    digests, unclear = collections.defaultdict(list), []
    for t in others:
        if _size(t.dims) in wanted:
            array = _array(t, folder)
            if array.size > 0 and np.all(array == array.flat[0]):
                unclear.append(t)
            else:
                digests[(array.dtype.str, _size(t.dims), _digest(array))].append(t.name)
    sizes = {(kind, size) for kind, size, _ in digests}
    missing = []
    for name, original in rest:
        original = np.asarray(original)
        hit = False
        for kind in sorted({k for k, size in sizes if size == original.size}):
            array = original.astype(np.dtype(kind))
            for form in (array, array.T) if array.ndim == 2 else (array,):
                same = digests.get((kind, original.size, _digest(form)), [])
                learned.update(same)
                hit |= bool(same)
        if hit:
            found.add(name)
        else:
            missing.append((name, original))
    # exporters keep equal tensors once
    lost, kept = {a.size for _, a in missing}, set()
    for t in stored:
        if t.name in learned and _size(t.dims) in lost:
            array = _array(t, folder)
            kept.add((array.dtype.str, _digest(array)))
    stands = lambda a: any((kind, _digest(a.astype(np.dtype(kind)))) in kept for kind in {k for k, _ in kept})
    shared = [name for name, a in missing if stands(a)]
    missing = [(name, a) for name, a in missing if name not in set(shared)]
    lost = {a.size for _, a in missing}
    return ([t.name for t in stored if t.name in learned], [name for name, _ in missing], [t.name for t in unclear if _size(t.dims) in lost], shared)


def _write(out_dir, model, names, missing=(), unclear=(), shared=()):
    if any('\n' in n or '\r' in n or n.startswith('#') for n in names):
        raise ValueError('a parameter has a name that does not fit on a line of its own')
    with open(os.path.join(out_dir, FILE), 'w', encoding='utf-8', newline='\n') as f:
        f.writelines(n + '\n' for n in names)
    learned = set(names)
    size = {t.name: _size(t.dims) for t in _floating(model)}
    return {
        'file': FILE,
        'tensors': len(names),
        'numbers': sum(size[n] for n in names),
        'other_tensors': len(size) - len(learned),
        'other_numbers': sum(s for n, s in size.items() if n not in learned),
        'not_in_the_graph': len(missing),
        'not_in_the_graph_first': list(missing)[:20],
        'unclear': list(unclear)[:20],
        'equal_to_another': len(shared),
        'equal_to_another_first': list(shared)[:20],
    }


def write(out_dir, originals):
    """Writes out_dir/parameters.txt for out_dir/model.onnx, `originals` being the original model's parameters (pairs of a
    name and an array), and returns what the record of the export says about it."""
    import onnx

    model = onnx.load(os.path.join(out_dir, 'model.onnx'), load_external_data=False)
    names, missing, unclear, shared = names_of(model, out_dir, originals)
    if not names:
        raise ValueError('none of the original parameters is in the exported model')
    return _write(out_dir, model, names, missing, unclear, shared)


def published(model, count):
    """The parameters of a model that its authors publish as ONNX: every floating-point initializer but the statistics of
    the normalisations. `count`: how many numbers the original model has; another sum is an error."""
    stored = _floating(model)
    total = sum(_size(t.dims) for t in stored)
    if total != count:
        raise ValueError(f'the file stores {total} floating-point numbers that could be parameters, and the model has {count}')
    return [t.name for t in stored]


def write_named(out_dir, names):
    """[`write`] by the names alone, for an exported model that keeps the published names. Returns the record; names that
    are not in the exported model (weights that were merged with others) are counted there."""
    import onnx

    model = onnx.load(os.path.join(out_dir, 'model.onnx'), load_external_data=False)
    stored, wanted = {t.name for t in _floating(model)}, set(names)
    return _write(out_dir, model, [t.name for t in _floating(model) if t.name in wanted], [n for n in names if n not in stored])


def read_originals(path, prefix='', graph_prefix=''):
    """The floating-point arrays of a `.npz` or `.safetensors` file, one at a time; with `prefix` only those whose name
    begins with it, with `graph_prefix` in its place."""
    import numpy as np

    if path.endswith('.npz'):
        with np.load(path, allow_pickle=False) as z:
            for name in z.files:
                if name.startswith(prefix):
                    array = z[name]
                    if array.dtype.kind == 'f':
                        yield graph_prefix + name[len(prefix):], array
        return
    # a safetensors file: the length of a JSON header, the header (type, shape and place of every tensor), the numbers
    with open(path, 'rb') as f:
        length = int.from_bytes(f.read(8), 'little')
        if length > os.path.getsize(path):
            raise ValueError(f'{path} is neither an .npz nor a .safetensors file')
        header = json.loads(f.read(length))
        for name, at in header.items():
            if name == '__metadata__' or not name.startswith(prefix) or at['dtype'] not in ('F64', 'F32', 'F16', 'BF16'):
                continue
            first, end = at['data_offsets']
            f.seek(8 + length + first)
            data = f.read(end - first)
            if at['dtype'] == 'BF16':  # the upper half of a 32-bit number
                array = (np.frombuffer(data, '<u2').astype('<u4') << 16).view('<f4')
            else:
                array = np.frombuffer(data, {'F64': '<f8', 'F32': '<f4', 'F16': '<f2'}[at['dtype']])
            yield graph_prefix + name[len(prefix):], array.reshape(at['shape'])


def line(record):
    text = f"  {record['file']}: {record['tensors']} learned tensors with {record['numbers']} numbers; {record['other_tensors']} other stored tensors with {record['other_numbers']}"
    if record['not_in_the_graph']:
        text += f"; {record['not_in_the_graph']} parameters of the original are not in the graph, the first: {', '.join(record['not_in_the_graph_first'][:3])}"
    if record['equal_to_another']:
        text += f"; {record['equal_to_another']} parameters had the same numbers as another one, whose tensor stands for them all in the graph: trained, they stay equal"
    if record['unclear']:
        text += f"; NOT TOLD APART (all their numbers are the same): {', '.join(record['unclear'][:3])}"
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='the exported model.onnx; parameters.txt is written beside it')
    p.add_argument('--originals', required=True, help="the original model's weights, .npz or .safetensors")
    p.add_argument('--prefix', default='', help='take only the weights whose name begins with this')
    p.add_argument('--graph-prefix', default='', help='what the graph has in the place of --prefix')
    a = p.parse_args()
    out_dir = os.path.dirname(os.path.abspath(a.model))
    if os.path.basename(a.model) != 'model.onnx':
        sys.exit('the exported model is called model.onnx')
    record = write(out_dir, read_originals(a.originals, a.prefix, a.graph_prefix))
    print(line(record))
    print(json.dumps(record, sort_keys=True))


if __name__ == '__main__':
    main()
