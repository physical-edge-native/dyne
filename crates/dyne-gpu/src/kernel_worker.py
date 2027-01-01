"""Runs the kernel flux_step.cu for crates/dyne-gpu/src/kernels.rs, which starts this program and keeps it open.

    python3 -I -c <this text>

Requests come on the standard input, a line of words and then bytes; each is answered on the standard output with the
line "ok <words>" or "error <text>", for "run" followed by bytes. Numbers are little-endian: REAL is float or double,
places are 32-bit whole numbers.

    start <cuda|c> <float|double> <faces> <leapfrog> <n> + n bytes of source   -> ok <device>
    part <own> <received> + places of the neighbours + coefficients (faces * own each)
    link <from> <to> <at> <n> + n places in the part `from`, whose values go to the part `to` from place `at` on
    grid <axes> <d0> <d1> <layers> <edge> + one REAL, the coefficient        -> ok
    slab <first> <count> <whole> <from> <end> <first step> <steps> <solid> + the values, those one step before if the problem
        is a leapfrog one, a byte per point if <solid> is 1
        -> ok <seconds of the steps> + the values of the layers from..end, and for leapfrog those one step before
    run <first step> <steps> + for every part: its values, its values one step before
        -> ok <seconds of the steps> + for every part: the same two after the last step

On a GPU everything stays there between the first and the last step. Needs numpy; `cuda` needs cupy, `c` a C compiler.
Written by an AI assistant (Claude Code), 2027-01-01.
"""
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time

BLOCK = 256  # threads that the GPU starts together


class Cuda:
    """The kernel on the first NVIDIA GPU, compiled by NVIDIA's compiler library through CuPy."""

    def __init__(self, source):
        import cupy
        self.xp = cupy
        if cupy.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError('there is no NVIDIA GPU')
        # no multiplication joined with an addition: the operations of the CPU
        self.module = cupy.RawModule(code=source, options=('--fmad=false',))
        self.kernel, self.grid = (self.module.get_function(f) for f in ('flux_step', 'grid_step'))
        name = cupy.cuda.runtime.getDeviceProperties(0)['name'].decode()
        memory = cupy.cuda.Device(0).mem_info[1] >> 20
        self.device = f'GPU {name}, {memory} MiB, cupy {cupy.__version__}, CUDA runtime {cupy.cuda.runtime.runtimeGetVersion()}'

    def array(self, x):
        return self.xp.asarray(x)

    def back(self, x):
        return self.xp.asnumpy(x)

    def wait(self):
        self.xp.cuda.Stream.null.synchronize()

    def start(self, np, kernel, n, *rest):
        # (cupy passes a Python int as 64 bits, and a numpy scalar as it is)
        kernel(((n + BLOCK - 1) // BLOCK,), (BLOCK,), tuple(np.int32(x) if isinstance(x, int) else x for x in (n, *rest)))


class CCompiler:
    """The kernel on the CPU, compiled by the computer's C compiler."""

    def __init__(self, source):
        import numpy
        self.xp = numpy
        compiler = os.environ.get('CC') or next(filter(None, map(shutil.which, ('cc', 'gcc', 'clang'))), None)
        if compiler is None:
            raise RuntimeError('no C compiler was found (CC, cc, gcc, clang)')
        # (a loaded library cannot be deleted on Windows)
        self.folder = tempfile.TemporaryDirectory(prefix='dyne-gpu-', ignore_cleanup_errors=True)
        text, library = (os.path.join(self.folder.name, f) for f in ('flux_step.c', 'flux_step.dll' if os.name == 'nt' else 'flux_step.so'))
        with open(text, 'w') as f:
            f.write(source)
        done = subprocess.run([compiler, '-std=c99', '-O2', '-ffp-contract=off', '-shared', *([] if os.name == 'nt' else ['-fPIC']), '-o', library, text], capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f'{compiler}: {done.stderr}')
        loaded = ctypes.CDLL(library)
        self.kernel, self.grid = loaded.flux_step, loaded.grid_step
        self.kernel.restype = self.grid.restype = None
        self.device = f'CPU, the kernel compiled by {os.path.basename(compiler)}'

    def array(self, x):
        return x.copy()

    def back(self, x):
        return x

    def wait(self):
        pass

    def start(self, np, kernel, *args):
        kinds = {np.float32: ctypes.c_float, np.float64: ctypes.c_double, int: ctypes.c_int}
        kernel(*(kinds[type(x)](x) if type(x) in kinds else ctypes.c_void_p(x.ctypes.data) for x in args))


class Problem:
    def __init__(self, np, target, real, faces, leapfrog, source):
        self.np, self.real = np, np.dtype({'float': '<f4', 'double': '<f8'}[real])
        self.on = {'cuda': Cuda, 'c': CCompiler}[target](source)
        self.faces, self.leapfrog = faces, leapfrog
        self.parts, self.links, self.grid = [], [], None

    def slab(self, first, count, whole, keep, step, steps, now, before, solid):
        """The steps of some layers of the grid; gives the layers `keep`, and the seconds."""
        on, np, (axes, d0, d1, layers, edge, k) = self.on, self.np, self.grid
        u, old = on.array(now), on.array(before)
        new, has_solid, solid = on.xp.zeros(len(now), dtype=self.real), int(len(solid) > 0), on.array(solid)
        on.wait()
        start = time.perf_counter()
        for s in range(step, step + steps):
            # a leapfrog scheme's first step: half the coefficient, and the values before are not read
            form = 0 if not self.leapfrog else 2 if s == 0 else 1
            on.start(np, on.grid, len(now), axes, d0, d1, layers, first, count, whole, edge, form, has_solid, k * k.dtype.type(0.5) if form == 2 else k, solid, u, old, new)
            # (without a step before, its tensor is written over)
            u, old, new = (new, u, old) if len(old) == len(new) else (new, old, u)
        on.wait()
        seconds = time.perf_counter() - start
        a, b = (x * d0 * d1 for x in keep)
        return seconds, [on.back(x[a:b]) for x in ([u, old] if self.leapfrog else [u])]

    def run(self, first, steps, given):
        """`given`: per part its values and the ones before. Returns the same after the steps, and the seconds."""
        on, state = self.on, []
        for (own, received, _, _), (values, before) in zip(self.parts, given):
            # three tensors that take turns: the values, the ones before, the next
            u, old, new = (on.xp.zeros(own + received, dtype=self.real) for _ in range(3))
            u[:own], old[:own] = on.array(values), on.array(before)
            state.append([u, old, new])
        on.wait()
        start = time.perf_counter()
        for s in range(first, first + steps):
            for a, b, at, sends in self.links:
                state[b][0][at:at + len(sends)] = state[a][0][sends]
            for (own, _, neighbour, k), (u, old, new) in zip(self.parts, state):
                on.start(self.np, on.kernel, own, self.faces, self.leapfrog, int(s == 0), neighbour, k, u, old, new)
            state = [[new, u, old] for u, old, new in state]
        on.wait()
        seconds = time.perf_counter() - start
        return seconds, [on.back(x[:p[0]]) for p, s in zip(self.parts, state) for x in s[:2]]


def serve(read, write, np):
    problem = None

    def numbers(n, kind):
        kind = np.dtype(kind)
        data = read.read(n * kind.itemsize)
        if len(data) != n * kind.itemsize:
            raise EOFError
        return np.frombuffer(data, dtype=kind)

    def request(words):
        nonlocal problem
        if words[0] == 'start':
            source = numbers(int(words[5]), 'u1').tobytes().decode()
            problem = Problem(np, words[1], words[2], int(words[3]), int(words[4]), source)
            return problem.on.device, []
        if words[0] == 'part':
            own, received = int(words[1]), int(words[2])
            n = own * problem.faces
            neighbour, k = numbers(n, '<i4'), numbers(n, problem.real)
            problem.parts.append((own, received, problem.on.array(neighbour), problem.on.array(k)))
            return '', []
        if words[0] == 'link':
            sends = numbers(int(words[4]), '<i4')
            problem.links.append((int(words[1]), int(words[2]), int(words[3]), problem.on.array(sends)))
            return '', []
        if words[0] == 'grid':
            problem.grid = (*(int(w) for w in words[1:6]), numbers(1, problem.real)[0])
            return '', []
        if words[0] == 'slab':
            first, count, whole, a, b, step, steps, has_solid = (int(w) for w in words[1:])
            n = count * problem.grid[1] * problem.grid[2]
            now = numbers(n, problem.real)
            before = numbers(n if problem.leapfrog else 0, problem.real)
            seconds, out = problem.slab(first, count, whole, (a, b), step, steps, now, before, numbers(n if has_solid else 0, 'u1'))
            return repr(seconds), [np.ascontiguousarray(x).tobytes() for x in out]
        if words[0] == 'run':
            given = [(numbers(p[0], problem.real), numbers(p[0], problem.real)) for p in problem.parts]
            seconds, out = problem.run(int(words[1]), int(words[2]), given)
            return repr(seconds), [np.ascontiguousarray(x).tobytes() for x in out]
        raise ValueError(f'unknown request {words[0]}')

    while True:
        line = read.readline()
        if not line:
            return
        try:
            words, blocks = request(line.decode().split())
            write.write(f'ok {words}'.rstrip().encode() + b'\n')
            for b in blocks:
                write.write(b)
        except EOFError:
            return
        except Exception as e:
            write.write(f"error {' '.join(f'{type(e).__name__}: {e}'.split())}\n".encode())
        write.flush()


def main():
    # the answers have the standard output for themselves: what a library prints goes to the error output
    out = os.dup(1)
    os.dup2(2, 1)
    if os.name == 'nt':
        import msvcrt
        for fd in (0, out):
            msvcrt.setmode(fd, os.O_BINARY)
    write = os.fdopen(out, 'wb')
    try:
        import numpy as np
    except ImportError as e:
        write.write(f'error {e}\n'.encode())
        write.flush()
        return
    serve(sys.stdin.buffer, write, np)


if __name__ == '__main__':
    main()
