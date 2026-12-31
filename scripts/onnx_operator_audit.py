#!/usr/bin/env python3
"""Compares Dyne's graph of operators with ONNX Runtime, operator by operator, on random inputs.

For every operator that OpGraph::from_onnx reads, models of one node are made: all combinations of the number types
below, many combinations of attributes, and each operand once given at run time and once stored in the model. Each model
is run by `dyne-onnx-run --graph` and by ONNX Runtime (its optimizations off). A model is either

  equal    the results agree (relative 1e-5, absolute 5e-6; whole numbers and conditions exactly),
  refused  Dyne stops with an error code (a clear answer, not a wrong one),
  WRONG    the results differ, or Dyne ends without an error code. One of these makes the script fail.

Models that ONNX Runtime itself does not run are left out (counted).

Needs numpy, onnx and onnxruntime. Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import collections
import concurrent.futures
import itertools
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper, numpy_helper

F32, F64, I32, I64, BOOL = T.FLOAT, T.DOUBLE, T.INT32, T.INT64, T.BOOL
NAMES = {F32: 'float32', F64: 'float64', I32: 'int32', I64: 'int64', BOOL: 'bool'}
NUMPY = {F32: np.float32, F64: np.float64, I32: np.int32, I64: np.int64, BOOL: np.bool_}
FLOATS, WHOLE = [F32, F64], [I32, I64]
ALL = FLOATS + WHOLE + [BOOL]
rng = np.random.default_rng(561)
cases = []


def values(dtype, shape, low=-3.0, high=3.0):
    if dtype in FLOATS:
        return rng.uniform(low, high, shape).astype(NUMPY[dtype])
    if dtype == BOOL:
        return rng.integers(0, 2, shape).astype(np.bool_)
    return rng.integers(int(np.ceil(low)), int(high) + 1, shape).astype(NUMPY[dtype])


def special(dtype, shape, nan=True):
    """Numbers at which definitions differ: not a number, infinite, signed zeros, halves, whole numbers of 40 bits.
    `nan=False`: for the smallest or largest of a set, where ONNX Runtime's own answer for a set with a NaN depends on the
    number type and on the NaN's place (Dyne: NaN)."""
    if dtype in FLOATS:
        pool = [np.nan if nan else 0.25, np.inf, -np.inf, 0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 1.0, -1.0, 3.7, -3.7]
    elif dtype == BOOL:
        pool = [0, 1]
    else:
        pool = [0, 1, -1, 2, -2, 7, -7, 2**31 - 1, -2**31] + ([2**40, -2**40, 2**32, 2**32 + 5] if dtype == I64 else [])
    count = int(np.prod(shape))
    return np.array([pool[k % len(pool)] for k in rng.permutation(max(count, len(pool)))[:count]]).reshape(shape).astype(NUMPY[dtype])


def case(op, inputs, attrs=None, fixed=(), opset=17, outputs=1, note='', only=None):
    """`inputs`: arrays (None: left out). `fixed`: operands that are always stored (shapes, axes). `only`: the ways to
    store the operands, as a list of sets of stored ones; else none, each one alone, all but each one, all."""
    free = [k for k, x in enumerate(inputs) if x is not None and k not in fixed]
    ways = [set(), set(free)] + [{k} for k in free] + [set(free) - {k} for k in free] if only is None else only
    seen = []
    for way in ways:
        stored = set(way) | set(fixed)
        if stored not in seen:
            seen.append(stored)
            cases.append((op, inputs, dict(attrs or {}), stored, opset, outputs, note))


def grid(**options):
    keys = list(options)
    for choice in itertools.product(*options.values()):
        yield {k: v for k, v in zip(keys, choice) if v is not None}


def i64(*v):
    return np.array(v, dtype=np.int64)


def make_cases():
    # Cast: every pair of types
    for a, b in itertools.product(ALL, ALL + [T.FLOAT16, T.INT8, T.UINT8, T.INT16, T.UINT32]):
        case('Cast', [values(a, (3, 4), -9, 9)], {'to': b}, note='plain')
        x = special(a, (3, 5))
        if a in FLOATS and b not in FLOATS + [BOOL, T.FLOAT16]:
            x = np.where(np.isfinite(x), x, 6.25).astype(x.dtype)  # not defined by ONNX outside the range
        case('Cast', [x], {'to': b}, note='special')
    # two operands, element by element: every pair of types, broadcast in three ways
    for op in ['Add', 'Sub', 'Mul', 'Div', 'Pow', 'Equal', 'Greater', 'GreaterOrEqual', 'LessOrEqual', 'And', 'Max', 'Min']:
        for a, b in itertools.product(ALL, ALL):
            if a != b and op != 'Pow':
                continue
            for sa, sb in [((2, 3), (2, 3)), ((2, 1, 3), (4, 1)), ((), (3,))]:
                x, y = values(a, sa), values(b, sb)
                if op == 'Div':
                    y = np.where(y == 0, 2, y).astype(y.dtype)
                if op == 'Pow':
                    x, y = np.abs(x) + (0 if a in FLOATS else 1), np.abs(y)
                    x, y = x.astype(NUMPY[a]), y.astype(NUMPY[b])
                case(op, [x, y], note='plain')
            if op != 'Div' or a in FLOATS:
                case(op, [special(a, (5, 6)), special(b, (5, 6))], note='special')
    for a in FLOATS + WHOLE:
        for op in ['Max', 'Min']:
            case(op, [values(a, (2, 3))], note='one operand')
            case(op, [values(a, (2, 3)), values(a, (3,)), values(a, (2, 1))], note='three operands')
    # one operand, element by element
    unary = {'Cos': {}, 'Elu': {'alpha': [None, 0.3]}, 'Erf': {}, 'Exp': {}, 'Gelu': {'approximate': [None, 'none', 'tanh']}, 'IsNaN': {}, 'LeakyRelu': {'alpha': [None, 0.2]}, 'Mish': {}, 'Neg': {}, 'Reciprocal': {}, 'Relu': {}, 'Sigmoid': {}, 'Sin': {}, 'Softplus': {}, 'Sqrt': {}, 'Tan': {}, 'Tanh': {}, 'Identity': {}}
    for op, options in unary.items():
        for a in ALL:
            for attrs in grid(**options):
                opset = {'Gelu': 20, 'Mish': 18}.get(op, 17)
                case(op, [values(a, (2, 3), 0.1 if op == 'Sqrt' else -3)], attrs, opset=opset, note='plain')
                case(op, [special(a, (3, 5))], attrs, opset=opset, note='special')
    for a in FLOATS + WHOLE:
        one = lambda v: np.array(v, dtype=NUMPY[a])
        for limits in [[], [one(-1)], [None, one(1)], [one(-1), one(1)], [one(2), one(-2)]]:
            case('Clip', [values(a, (3, 4))] + limits, note='limits')
        case('Clip', [special(a, (3, 5)), one(-1), one(1)], note='special')
    # sums and the like over axes
    for op in ['ReduceMean', 'ReduceMin', 'ReduceSum', 'ReduceSumSquare']:
        for a in FLOATS + WHOLE + [BOOL]:
            for attrs in grid(keepdims=[None, 0, 1], noop_with_empty_axes=[None, 1]):
                for axes in [None, i64(), i64(1), i64(-1, 0), i64(0, 1, 2)]:
                    x = values(a, (2, 3, 4))
                    case(op, [x, axes], attrs, fixed=(1,), opset=20 if op == 'ReduceMin' else 18, note='axes as input')
            for attrs in grid(keepdims=[None, 0], axes=[None, [1], [-1, 0]]):
                case(op, [values(a, (2, 3, 4))], attrs, opset=11, note='axes as attribute')
            if op == 'ReduceMin':
                case(op, [special(a, (4, 5), nan=False), i64(1)], fixed=(1,), opset=20, note='special')
        for a in WHOLE:
            case(op, [special(a, (4, 5)), i64(1)], fixed=(1,), opset=20 if op == 'ReduceMin' else 18, note='large')
    for a in FLOATS + WHOLE:
        for attrs in grid(exclusive=[None, 1], reverse=[None, 1]):
            for axis in [0, 1, -1]:
                case('CumSum', [values(a, (3, 4)), np.array(axis, dtype=np.int64)], attrs, fixed=(1,))
                case('CumSum', [values(a, (3, 4)), np.array([axis], dtype=np.int32)], attrs, fixed=(1,))
    for a in FLOATS:
        for axis in [None, 0, 1, -1, -2]:
            for opset in [11, 13]:
                case('Softmax', [values(a, (2, 3, 4))], {} if axis is None else {'axis': axis}, opset=opset)
        case('Softmax', [np.array([[1000, 1000, -1000], [-np.inf, 0, 1], [np.nan, 0, 1]], dtype=NUMPY[a])], note='special')
        for axis, eps in itertools.product([None, 1, -2, 0], [None, 0.1]):
            at = {None: 2, 1: 1, -2: 1, 0: 0}[axis]
            shape = (2, 3, 4)
            attrs = {k: v for k, v in [('axis', axis), ('epsilon', eps)] if v is not None}
            for bias in [None, values(a, shape[at:])]:
                case('LayerNormalization', [values(a, shape), values(a, shape[at:]), bias], attrs)
        for eps in [None, 0.1]:
            attrs = {} if eps is None else {'epsilon': eps}
            for shape in [(2, 3), (2, 3, 4), (2, 3, 2, 2)]:
                case('BatchNormalization', [values(a, shape), values(a, (3,)), values(a, (3,)), values(a, (3,)), values(a, (3,), 0.1, 2)], attrs, only=[set(), {1, 2, 3, 4}, {3, 4}])
        case('BatchNormalization', [values(a, (2, 3)), values(a, (3,)), values(a, (3,)), values(a, (3,)), values(a, (3,), 0.1, 2)], {'momentum': 0.5, 'training_mode': 0}, only=[{1, 2, 3, 4}])
    # products
    for a in FLOATS + WHOLE:
        for sa, sb in [((2, 3), (3, 4)), ((3,), (3, 4)), ((2, 3), (3,)), ((3,), (3,)), ((5, 2, 3), (3, 4)), ((5, 1, 2, 3), (4, 3, 2)), ((1, 3), (6, 3, 1))]:
            case('MatMul', [values(a, sa), values(a, sb)])
        for ta, tb, alpha, beta in itertools.product([None, 1], [None, 1], [None, 0.5], [None, 0.0, 2.0]):
            attrs = {k: v for k, v in [('transA', ta), ('transB', tb), ('alpha', alpha), ('beta', beta)] if v is not None}
            x, y = values(a, (3, 2) if ta else (2, 3)), values(a, (4, 3) if tb else (3, 4))
            for c in [None, values(a, (4,)), values(a, (2, 1)), values(a, ())]:
                case('Gemm', [x, y, c], attrs, only=[set(), {1, 2} if c is not None else {1}])
        for equation, shapes in [('ij,jk->ik', [(2, 3), (3, 4)]), ('ij,jk', [(2, 3), (3, 4)]), ('ij->ji', [(2, 3)]), ('ii->i', [(3, 3)]), ('ii', [(3, 3)]), ('i,j->ij', [(2,), (3,)]), ('bij,bjk->bik', [(2, 3, 4), (2, 4, 2)]), ('ij->', [(2, 3)]), ('ba', [(2, 3)]), ('ij,j,i->i', [(2, 3), (3,), (2,)]), ('...ij->...ji', [(2, 3, 4)]), (' i j , j k -> i k ', [(2, 3), (3, 4)])]:
            case('Einsum', [values(a, s) for s in shapes], {'equation': equation}, only=[set(), {len(shapes) - 1}])
    # windows
    for a in FLOATS:
        for size, group in itertools.product([(7,), (5, 6), (3, 4, 3)], [1, 2]):
            r = len(size)
            for strides, dilations, pads, auto in [(None, None, None, None), ([2] * r, None, [1] * 2 * r, None), (None, [2] * r, [2] * 2 * r, None), ([2] * r, None, None, 'SAME_UPPER'), ([2] * r, None, None, 'SAME_LOWER'), (None, None, None, 'VALID'), (None, None, [1] * r + [0] * r, None), (None, [2] * r, None, 'SAME_UPPER')]:
                attrs = {k: v for k, v in [('strides', strides), ('dilations', dilations), ('pads', pads), ('auto_pad', auto), ('group', group)] if v is not None}
                w = values(a, (4, 4 // group) + (2,) * r)
                case('Conv', [values(a, (2, 4) + size), w], attrs, only=[set(), {1}])
                case('Conv', [values(a, (2, 4) + size), values(a, (4, 4 // group) + (3,) * r), values(a, (4,))], {**attrs, 'kernel_shape': [3] * r}, only=[{1, 2}])
                case('ConvTranspose', [values(a, (2, 4) + size), values(a, (4, 2) + (3,) * r), values(a, (2 * group,))], attrs, only=[set(), {1, 2}])
                if strides:
                    case('ConvTranspose', [values(a, (2, 4) + size), values(a, (4, 2) + (3,) * r)], {**attrs, 'output_padding': [1] * r}, only=[{1}])
                    case('ConvTranspose', [values(a, (2, 4) + size), values(a, (4, 2) + (3,) * r)], {**{k: v for k, v in attrs.items() if k != 'pads'}, 'output_shape': [2 * s for s in size]}, only=[{1}])
                if group == 1:
                    pool = {k: v for k, v in attrs.items() if k != 'group'}
                    for ceil in [None, 1]:
                        more = {} if ceil is None else {'ceil_mode': 1}
                        case('MaxPool', [values(a, (2, 3) + size)], {**pool, **more, 'kernel_shape': [2] * r}, only=[set()])
                        for include in [None, 1]:
                            inside = {} if include is None else {'count_include_pad': 1}
                            case('AveragePool', [values(a, (2, 3) + size)], {**pool, **more, **inside, 'kernel_shape': [2] * r}, opset=19, only=[set()])
        case('MaxPool', [special(a, (1, 2, 4, 4), nan=False)], {'kernel_shape': [2, 2]}, only=[set()], note='special')
        case('GlobalAveragePool', [values(a, (2, 3, 4))])
        case('GlobalAveragePool', [values(a, (2, 3, 4, 2))])
        for mode, transform in itertools.product(['nearest', 'linear', 'cubic'], ['half_pixel', 'pytorch_half_pixel', 'align_corners', 'asymmetric', 'half_pixel_symmetric', 'tf_crop_and_resize']):
            for scales, sizes in [([1, 1, 2, 2], None), ([1, 1, 0.6, 1.7], None), (None, [1, 2, 7, 3]), (None, [1, 2, 1, 5])]:
                for extra in {'nearest': grid(nearest_mode=[None, 'round_prefer_ceil', 'floor', 'ceil']), 'linear': grid(antialias=[None, 1]), 'cubic': grid(cubic_coeff_a=[None, -0.5], exclude_outside=[None, 1])}[mode]:
                    sc = None if scales is None else np.array(scales, dtype=np.float32)
                    sz = None if sizes is None else i64(*sizes)
                    case('Resize', [values(a, (1, 2, 4, 5)), None, sc, sz], {'mode': mode, 'coordinate_transformation_mode': transform, **extra}, fixed=(2, 3), opset=18, only=[set()])
    for a in WHOLE:
        case('Resize', [values(a, (1, 2, 4, 5)), None, np.array([1, 1, 2, 2], dtype=np.float32)], {'mode': 'nearest'}, fixed=(2,), only=[set()])
        case('MaxPool', [values(a, (1, 2, 4, 4))], {'kernel_shape': [2, 2]}, only=[set()])
    # operators that move elements, for every type
    for a in ALL:
        x = values(a, (2, 3, 4), -9, 9)
        for axis in [None, 0, 1, 2, 3, -1]:
            case('Flatten', [x], {} if axis is None else {'axis': axis})
        for shape in [(4, 6), (-1,), (0, -1), (2, 0, 2, 2), (1, 24, 1)]:
            case('Reshape', [x, i64(*shape)], fixed=(1,))
        case('Reshape', [values(a, (0, 3)), i64(0, 5)], {'allowzero': 1}, fixed=(1,))
        case('Reshape', [values(a, (0, 3)), i64(3, 0)], {'allowzero': 1}, fixed=(1,))
        for axes in [None, i64(0), i64(-1), i64(0, 2)]:
            case('Squeeze', [values(a, (1, 3, 1)), axes], fixed=(1,))
        for axes in [i64(0), i64(-1), i64(0, 2), i64(3, 1)]:
            case('Unsqueeze', [x, axes], fixed=(1,))
        for perm in [None, [1, 0, 2], [2, 0, 1]]:
            case('Transpose', [x], {} if perm is None else {'perm': perm})
        for axis in [0, 1, -1]:
            case('Concat', [x, values(a, x.shape), values(a, x.shape)], {'axis': axis})
        for starts, ends, axes, steps in [((0,), (2,), None, None), ((1, 0), (3, 2**40), (1, 2), None), ((-1,), (-100,), (2,), (-1,)), ((-100,), (100,), (1,), (2,)), ((3, 2), (0, 0), (-1, -2), (-2, -1)), ((2,), (1,), (1,), None), ((100,), (-100,), (0,), (-1,))]:
            case('Slice', [x, i64(*starts), i64(*ends), None if axes is None else i64(*axes), None if steps is None else i64(*steps)], fixed=(1, 2, 3, 4))
        for axis, indices in [(0, i64(1, -1, 0)), (1, i64(2)), (2, np.array([[0, 3], [-4, 1]])), (-1, np.array(2)), (1, np.array([1, 0], dtype=np.int32))]:
            case('Gather', [x, indices], {'axis': axis})
        for axis, split in [(0, None), (2, None), (2, i64(1, 3)), (-1, i64(0, 4))]:
            case('Split', [x, split], {'axis': axis}, fixed=(1,), opset=13, outputs=2)
        case('Split', [x], {'axis': 2, 'num_outputs': 3}, opset=18, outputs=3)
        for shape in [(2, 3, 4), (5, 1, 1, 4), (3, 1), (1,)]:
            case('Expand', [values(a, (3, 1)), i64(*shape)], fixed=(1,))
        for start, end in [(None, None), (1, None), (-2, -1), (0, 100), (2, 1)]:
            case('Shape', [x], {k: v for k, v in [('start', start), ('end', end)] if v is not None}, opset=15)
        case('Where', [values(BOOL, (2, 1, 4)), values(a, (3, 1)), values(a, (2, 3, 4))])
        case('Where', [values(BOOL, (4,)), special(a, (3, 4)), special(a, (3, 4))], note='special')
        for reduction in [None, 'none', 'add', 'mul', 'max']:
            attrs = {} if reduction is None else {'reduction': reduction}
            case('ScatterND', [values(a, (4, 3)), i64(1, 3, -1).reshape(3, 1), values(a, (3, 3))], attrs, fixed=(1,), opset=18)
            if reduction in ('add', 'mul', 'max'):
                case('ScatterND', [values(a, (4, 3)), i64(1, 1, 0, 2, 1, 1).reshape(3, 2), values(a, (3,))], attrs, fixed=(1,), opset=18)
        case('ConstantOfShape', [i64(2, 3)], {'value': helper.make_tensor('v', a, [1], [1])}, fixed=(0,))
    case('ConstantOfShape', [i64(2, 3)], fixed=(0,))
    case('ConstantOfShape', [i64()], fixed=(0,))
    for a in FLOATS + WHOLE:
        for r in [(0, 5, 1), (5, -4, -2), (1, 1, 1), (3, 0, 1), (-2, 9, 3)] + ([(0.1, 1, 0.3), (1, 0, -0.25)] if a in FLOATS else []):
            case('Range', [np.array(v, dtype=NUMPY[a]) for v in r], fixed=(0, 1, 2))
        case('Constant', [], {'value': numpy_helper.from_array(values(a, (2, 3)))})
    case('Constant', [], {'value': numpy_helper.from_array(values(BOOL, (2, 3)))})
    for attrs in [{'value_float': 0.1}, {'value_floats': [0.1, 2.0]}, {'value_int': -3}, {'value_ints': [1, -2]}]:
        case('Constant', [], attrs)


def model_of(c):
    op, inputs, attrs, stored, opset, outputs, _ = c
    names = ['' if x is None else f'x{k}' for k, x in enumerate(inputs)]
    while names and not names[-1]:
        names.pop()
    given = [helper.make_tensor_value_info(f'x{k}', helper.np_dtype_to_tensor_dtype(x.dtype), x.shape) for k, x in enumerate(inputs) if x is not None and k not in stored]
    kept = [numpy_helper.from_array(x, f'x{k}') for k, x in enumerate(inputs) if x is not None and k in stored]
    out = [f'y{k}' for k in range(outputs)]
    node = helper.make_node(op, names, out, name='n', **attrs)
    graph = helper.make_graph([node], 'one', given, [onnx.ValueInfoProto(name=o) for o in out], kept)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)], ir_version=8)
    try:
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    except Exception:
        return None
    return model if all(o.type.HasField('tensor_type') for o in model.graph.output) else None


def run(job):
    k, c, args = job
    op, inputs, attrs, stored, opset, _, note = c
    model = model_of(c)
    if model is None:
        return k, 'no reference', ''
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level, options.intra_op_num_threads, options.inter_op_num_threads = 4, 1, 1
    try:
        session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
        want = session.run(None, {f'x{j}': x for j, x in enumerate(inputs) if x is not None and j not in stored})
    except Exception:
        return k, 'no reference', ''
    folder = os.path.join(args.out, str(k))
    os.makedirs(folder)
    onnx.save(model, os.path.join(folder, 'model.onnx'))
    command = [args.run_bin, os.path.join(folder, 'model.onnx')] + ([] if args.evaluator else ['--graph']) + ['--rtol', '1e-5', '--atol', '5e-6']
    for flag, arrays in [('--input', [x for j, x in enumerate(inputs) if x is not None and j not in stored]), ('--expect', want)]:
        for j, x in enumerate(arrays):
            path = os.path.join(folder, f'{flag[2:]}_{j}.pb')
            with open(path, 'wb') as f:
                f.write(numpy_helper.from_array(np.asarray(x)).SerializeToString())
            command += [flag, path]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    text = (done.stdout + done.stderr).strip()
    if done.returncode == 0:
        shutil.rmtree(folder)
        return k, 'equal', ''
    code = re.search(r'\bE_[A-Z_]+', text)
    if code and 'panicked' not in text:
        shutil.rmtree(folder)
        return k, 'refused', code.group(0)
    return k, 'WRONG', text.splitlines()[-1][:220] if text else f'exit code {done.returncode}'


def describe(c):
    op, inputs, attrs, stored, opset, _, note = c
    kinds = ', '.join('-' if x is None else NAMES[helper.np_dtype_to_tensor_dtype(x.dtype)] + str(list(x.shape)) + (' stored' if k in stored else '') for k, x in enumerate(inputs))
    shown = {k: (NAMES.get(v, T.DataType.Name(v)) if op == 'Cast' else '...' if isinstance(v, T) else v) for k, v in attrs.items()}
    return f'{op}({kinds}) {shown} opset {opset} {note}'.rstrip()


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run-bin', default='target/release/dyne-onnx-run')
    p.add_argument('--out', default='target/onnx-operator-audit', help='made anew; the models that differ stay there')
    p.add_argument('--only', help='one operator')
    p.add_argument('--evaluator', action='store_true', help='check the evaluator without the graph (dyne-onnx-run without --graph) instead')
    p.add_argument('--refused', action='store_true', help='list what is refused, too')
    p.add_argument('--jobs', type=int, default=os.cpu_count())
    args = p.parse_args()
    shutil.rmtree(args.out, ignore_errors=True)
    os.makedirs(args.out)
    make_cases()
    jobs = [(k, c, args) for k, c in enumerate(cases) if args.only in (None, c[0])]
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, jobs))
    count = collections.defaultdict(collections.Counter)
    for k, result, _ in results:
        count[cases[k][0]][result] += 1
    total = sum(count.values(), collections.Counter())
    print(f'{"operator":22}{"equal":>7}{"refused":>9}{"WRONG":>7}{"no reference":>14}')
    for op in sorted(count) + ['all']:
        c = total if op == 'all' else count[op]
        print(f'{op:22}{c["equal"]:7}{c["refused"]:9}{c["WRONG"]:7}{c["no reference"]:14}')
    if args.refused:
        listed = collections.Counter()
        for k, result, code in results:
            if result == 'refused':
                c = cases[k]
                kinds = ', '.join('-' if x is None else NAMES[helper.np_dtype_to_tensor_dtype(x.dtype)] + (' stored' if j in c[3] else '') for j, x in enumerate(c[1]))
                listed[f'{code} {c[0]}({kinds})' + (f' to {T.DataType.Name(c[2]["to"])}' if c[0] == 'Cast' else '')] += 1
        for what, n in sorted(listed.items()):
            print(f'refused {n:4} x {what}')
    for k, result, text in results:
        if result == 'WRONG':
            print(f'WRONG {k}: {describe(cases[k])}\n      {text}')
    sys.exit(1 if total['WRONG'] or not total['equal'] else 0)


if __name__ == '__main__':
    main()
