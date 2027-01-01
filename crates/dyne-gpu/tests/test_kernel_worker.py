"""How src/kernel_worker.py calls a GPU, with a stand-in for cupy that runs the kernel through the C compiler (issue #585).
Needs numpy and a C compiler.

    python3 crates/dyne-gpu/tests/test_kernel_worker.py

Written by an AI assistant (Claude Code), 2027-01-01.
"""
import importlib.util
import os
import sys
import types
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
spec = importlib.util.spec_from_file_location('kernel_worker', os.path.join(SRC, 'kernel_worker.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
with open(os.path.join(SRC, 'flux_step.cu')) as f:
    SOURCE = '#define REAL double\n' + f.read()


def stand_in(devices, calls):
    """cupy, as far as the program uses it."""
    class RawModule:
        def __init__(self, code, options):
            calls.append(options)
            self.c = worker.CCompiler(code)

        def get_function(self, name):
            assert name == 'flux_step'

            def launch(grid, block, args):
                # cupy passes a numpy scalar as it is, and a Python int as 64 bits, which the kernel does not take
                assert all(type(x) is np.int32 for x in args[:4]) and all(isinstance(x, np.ndarray) for x in args[4:])
                n = int(args[0])
                assert n <= grid[0] * block[0] < n + block[0]
                calls.append((grid, block))
                self.c.step(np, *(int(x) for x in args[:4]), *args[4:])
            return launch

    runtime = types.SimpleNamespace(getDeviceCount=lambda: devices, getDeviceProperties=lambda d: {'name': b'Stand-in'}, runtimeGetVersion=lambda: 130000)
    cuda = types.SimpleNamespace(runtime=runtime, Device=lambda d: types.SimpleNamespace(mem_info=(0, 6 << 30)), Stream=types.SimpleNamespace(null=types.SimpleNamespace(synchronize=lambda: None)))
    return types.SimpleNamespace(__version__='14', cuda=cuda, RawModule=RawModule, asarray=np.array, asnumpy=np.asarray, zeros=np.zeros)


class Gpu(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop('cupy', None)

    def test_the_kernel_is_started_on_a_gpu(self):
        calls = []
        sys.modules['cupy'] = stand_in(1, calls)
        p = worker.Problem(np, 'cuda', 'double', 2, 0, SOURCE)
        self.assertEqual(calls, [('--fmad=false',)])
        self.assertIn('GPU Stand-in, 6144 MiB', p.on.device)
        # heat on a line of 300 units in two parts of 200 and 100
        for own, neighbour in [(200, [[-1, *range(199)], [*range(1, 200), 200]]), (100, [[100, *range(99)], [*range(1, 100), -1]])]:
            p.parts.append((own, 1, np.array(neighbour, '<i4').ravel(), np.full(2 * own, 0.25)))
        p.links += [(0, 1, 100, np.array([199], '<i4')), (1, 0, 200, np.array([0], '<i4'))]
        x = np.arange(300.0) ** 2 % 17
        _, out = p.run(0, 5, [(x[:200], x[:200]), (x[200:], x[200:])])
        for _ in range(5):
            flux = 0.25 * np.diff(x)
            x = x + (-np.concatenate([[0], flux]) + np.concatenate([flux, [0]]))
        np.testing.assert_array_equal(np.concatenate([out[0], out[2]]), x)
        self.assertEqual(calls[1:3], [((1,), (256,)), ((1,), (256,))])

    def test_no_gpu_is_an_error(self):
        sys.modules['cupy'] = stand_in(0, [])
        with self.assertRaisesRegex(RuntimeError, 'there is no NVIDIA GPU'):
            worker.Problem(np, 'cuda', 'double', 2, 0, SOURCE)


if __name__ == '__main__':
    unittest.main()
