"""Takes the ONNX project's test data for single nodes through `dyne partition` and `dyne run` (issue #648).

    python3 scripts/onnx_node_split.py --out DIR [--dyne target/release/dyne] [--write] [--only NAME ...]

scripts/onnx_node_check.py runs the same cases on one device. An operator counts as supported only when a model with it
can also be divided and run, so here every case of a supported operator (the list of `dyne-onnx-ops --supported`; without
the "_expanded" variants) is divided over two devices and run with the case's inputs. The values have to be the official
ones, |got - expected| <= 1e-5 * (1 + |expected|), and the divided run has to have the bits of the run on one device
(`--verify-single`).

Two forms of every case are tried:

- as it is;
- if that does not pass and the case gives axes, shapes, indices, limits or scales as inputs: with these stored in the
  model, as exported models mostly have them. What they say then is known when the model is divided. An operator that
  makes a constant (Constant, ConstantOfShape, Range) leaves nothing to compute then; its result, where it is of 32-bit numbers, is
  added to an input of the model.

A few cases have not-a-number among their official values. `--verify-single` does not vouch for such a run; here it counts when
the command says that the bits are those of one device and a run without the option gives the official values.

Where the two devices can each have a part, each gets one (`parts=all`); a case too small for that runs on one
(`parts=auto`), and its result says so.

The results are compared with scripts/onnx_node_split.txt, one line per case:

    NAME  AS-IT-IS  STORED       each `divided`, `one-part`, or the error's code; `-`: not tried

The exit status is 1 when a case has another result than its line, for the better too, so that the file says what holds.
Cases the file does not know (another version of the onnx package) are counted and do not fail. Wrong values, or a divided run
with other bits, always fail. --write writes the file anew.

Training is not tried. Needs numpy and onnx. Written by an AI assistant (Claude Code), 2027-01-02.
"""
import argparse
import collections
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = os.path.join(HERE, 'onnx_node_split.txt')

# the package writes this case's expected values with 4 decimals (see onnx_node_check.py)
FOUR_DECIMALS = {'test_averagepool_2d_ceil_last_window_starts_on_pad'}
# operators whose inputs after the first are settings that may be decimals: limits, scales
SETTINGS = {'Clip', 'Resize'}
# operators that make a constant from stored numbers
MAKES = {'Constant', 'ConstantOfShape', 'Range'}


def call(args):
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8')
    return p.returncode, p.stdout, p.stderr


def code_of(said):
    """The code of the error a command wrote, its last line of JSON."""
    for line in reversed(said.strip().split('\n')):
        try:
            return json.loads(line)['code']
        except (ValueError, KeyError, TypeError):
            continue
    return 'no-error-code'


def tried(dyne, folder, model, inputs, outputs, loose):
    """`divided`, `one-part`, an error's code, or `WRONG ...`."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(os.path.join(folder, 'in'))
    path = os.path.join(folder, 'm.onnx')
    onnx.save(model, path)
    for i, x in enumerate(inputs):
        with open(os.path.join(folder, 'in', f'input_{i}.pb'), 'wb') as f:
            f.write(numpy_helper.from_array(x).SerializeToString())
    out = os.path.join(folder, 'out')
    for parts in ('all', 'auto'):
        status, _, said = call([dyne, 'partition', path, '--devices', '2', '--set', 'parts=' + parts, '--fallback', 'forbid',
                                '--fallback-plans', 'never', '-o', out])
        if status == 0:
            break
    else:
        return code_of(said)
    with open(os.path.join(out, 'plan.json'), encoding='utf-8') as f:
        count = len(json.load(f)['parts'])
    got = os.path.join(folder, 'got')
    run = [dyne, 'run', out, '--inputs', os.path.join(folder, 'in'), '--outputs', got]
    status, text, said = call(run + ['--verify-single'])
    if 'equal to one device bit for bit: NO' in text + said:
        return 'WRONG: other bits than on one device'
    finite = all(np.isfinite(x).all() for x in outputs if x.dtype.kind == 'f')
    if status != 0 and not finite and 'did not stay finite' in said and 'equal to one device bit for bit: yes' in said:
        text = said
        status, _, said = call(run)
    if status != 0:
        return code_of(said)
    if 'equal to one device bit for bit: yes' not in text:
        return 'WRONG: the run does not say that it has the bits of one device'
    for k, want in enumerate(outputs):
        file = os.path.join(got, f'output_{k}.pb')
        if not os.path.exists(file):
            return f'WRONG: no output {k}'
        have = numpy_helper.to_array(onnx.load_tensor(file))
        if have.shape != want.shape:
            return f'WRONG: output {k} has the shape {have.shape}, not {want.shape}'
        a, b = have.astype(float), want.astype(float)
        with np.errstate(all='ignore'):
            near = (np.abs(a - b) <= (1e-3 if loose else 1e-5) * (1 + np.abs(b))) | (a == b) | (np.isnan(a) & np.isnan(b))
        if not near.all():
            return f'WRONG: output {k} is not the official one'
    return 'divided' if count == 2 else 'one-part'


def both(job):
    import onnx
    from onnx import numpy_helper
    dyne, folder, name, op, model, inputs, outputs = job
    loose = name in FOUR_DECIMALS
    first = tried(dyne, folder, model, inputs, outputs, loose)
    makes = op in MAKES and all(x.dtype == 'float32' for x in outputs)
    whole = [i for i, x in enumerate(inputs) if makes or (i > 0 and (x.dtype.kind == 'i' or op in SETTINGS))]
    if first in ('divided', 'one-part') or first.startswith('WRONG') or not (whole or makes):
        return name, op, first, '-'
    stored = onnx.ModelProto()
    stored.CopyFrom(model)
    del stored.graph.input[:]
    left = []
    for i, (port, x) in enumerate(zip(model.graph.input, inputs)):
        if i in whole:
            stored.graph.initializer.append(numpy_helper.from_array(x, port.name))
        else:
            stored.graph.input.append(port)
            left.append(x)
    if makes:
        import numpy as np
        made = outputs[0]
        z = (np.arange(made.size, dtype=np.float32).reshape(made.shape) - 2.5) / 3
        stored.graph.node.append(onnx.helper.make_node('Add', [model.graph.output[0].name, 'z'], ['sum']))
        stored.graph.input.append(onnx.helper.make_tensor_value_info('z', onnx.TensorProto.FLOAT, made.shape))
        del stored.graph.output[:]
        stored.graph.output.append(onnx.helper.make_tensor_value_info('sum', onnx.TensorProto.FLOAT, made.shape))
        left, outputs = [z], [made + z]
    return name, op, first, tried(dyne, folder, stored, left, outputs, loose)


def cases(supported):
    import numpy as np
    import onnx
    from onnx import numpy_helper
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        from onnx.backend.test.case.node import collect_testcases
        found = collect_testcases(None)
    array = lambda x: numpy_helper.to_array(x) if isinstance(x, onnx.TensorProto) else np.asarray(x)
    for c in found:
        nodes = c.model.graph.node
        if '_expanded' in c.name or len(nodes) != 1 or nodes[0].op_type not in supported or not c.data_sets:
            continue
        inputs, outputs = c.data_sets[0]
        try:
            yield c.name, nodes[0].op_type, c.model, [array(x) for x in inputs], [array(x) for x in outputs]
        except (ValueError, TypeError):  # a sequence or nothing in place of a tensor
            continue


def main():
    here = os.path.join(HERE, '..', 'target', 'release')
    exe = '.exe' if os.name == 'nt' else ''
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--out', required=True)
    a.add_argument('--dyne', default=os.path.join(here, 'dyne' + exe))
    a.add_argument('--ops-bin', default=os.path.join(here, 'dyne-onnx-ops' + exe))
    a.add_argument('--write', action='store_true')
    a.add_argument('--only', nargs='*')
    a = a.parse_args()
    status, listed, said = call([a.ops_bin, '--supported'])
    if status != 0:
        sys.exit(said)
    supported = {line.split()[0] for line in listed.split('\n') if line.strip()}
    jobs = [(a.dyne, os.path.join(a.out, name), name, op, m, i, o) for name, op, m, i, o in cases(supported) if not a.only or name in a.only]
    if not jobs:
        sys.exit('no case')
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        results = sorted(pool.map(both, jobs))
    wrong = [r for r in results if any(x.startswith('WRONG') for x in r[2:])]
    for name, _, first, second in wrong:
        print(f'{name}: {first if first.startswith("WRONG") else second}')
    if a.write:
        if wrong or a.only:
            sys.exit('not written')
        import onnx
        with open(EXPECTED, 'w', encoding='utf-8', newline='\n') as f:
            f.write(f'# What scripts/onnx_node_split.py finds: case, as it is, with its settings stored. onnx {onnx.__version__}\n')
            f.writelines(f'{name} {first} {second}\n' for name, _, first, second in results)
    with open(EXPECTED, encoding='utf-8') as f:
        expected = {line.split()[0]: tuple(line.split()[1:]) for line in f if line.strip() and not line.startswith('#')}
    other = [r for r in results if r not in wrong and r[0] in expected and expected[r[0]] != r[2:]]
    for name, _, first, second in other:
        print(f'{name}: {first} {second}, and {" ".join(expected[name])} in {os.path.basename(EXPECTED)}')
    passes = lambda x: x in ('divided', 'one-part')
    of = collections.defaultdict(list)
    for r in results:
        of[r[1]].append(r)
    never = sorted(op for op in supported if not any(passes(x) for r in of[op] for x in r[2:])) if not a.only else []
    if never:
        print('operators without a case that passes: ' + ', '.join(never))
    count = lambda test: sum(1 for r in results if test(r))
    new = count(lambda r: r[0] not in expected)
    print(f'{len(results)} cases of {len(of)} operators: {count(lambda r: passes(r[2]))} pass as they are, '
          f'{count(lambda r: passes(r[3]))} more with their settings stored ({count(lambda r: "divided" in r[2:])} of these on two devices); '
          f'{count(lambda r: not any(passes(x) for x in r[2:]) and r not in wrong)} refused, {len(wrong)} wrong, {len(other)} not as listed, {new} not in the list')
    shutil.rmtree(a.out, ignore_errors=True)
    return 1 if wrong or other or never else 0


if __name__ == '__main__':
    sys.exit(main())
