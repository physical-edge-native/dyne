"""Computes ONNX files with ONNX Runtime for crates/dyne-gpu/src/ort.rs, which starts this program and keeps it open.

    python3 -I -c <this text>

Reads requests from the standard input and answers each on the standard output. A request is a line of words, for some
followed by bytes; an answer is the line "ok <words>" or "error <text>", for some followed by bytes.

    hello                       -> ok <onnxruntime's version> <available providers, joined by commas>
    gpu                         -> ok <name, memory, driver of the first NVIDIA GPU, as nvidia-smi gives them, or nothing>
    load <provider> <n> + n bytes of an ONNX file   -> ok <session number> <1 if every operator is on the provider, else 0>
    run <session> + the inputs' bytes, in the order of the file     -> ok <seconds of the run> + the outputs' bytes

    unload <session>            -> ok, and its memory is given back

The inputs and outputs have one dimension of a fixed length; their numbers are little-endian. A provider that ONNX
Runtime could not start is an error: by itself it would go on with the CPU.

Needs numpy and onnxruntime. Written by an AI assistant (Claude Code), 2027-01-01.
"""
import gc
import os
import subprocess
import sys
import time

TYPES = {'tensor(float)': '<f4', 'tensor(double)': '<f8', 'tensor(int64)': '<i8'}
OPTIONS = {
    # TensorFloat-32 would compute products of 32-bit numbers with 10 bits of each factor
    'CUDAExecutionProvider': {'use_tf32': '0'},
}


def sessions_of(ort, provider, model):
    """A session on `provider`, and whether every operator is on it."""
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} is not in this onnxruntime package, which has {', '.join(ort.get_available_providers())}")
    chosen = [(provider, OPTIONS.get(provider, {}))]
    if provider == 'CPUExecutionProvider':
        return ort.InferenceSession(model, ort.SessionOptions(), providers=chosen), True

    def start(strict):
        options = ort.SessionOptions()
        if provider == 'DmlExecutionProvider':
            # what its documentation asks for
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if strict:
            options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
        session = ort.InferenceSession(model, options, providers=chosen)
        if provider not in session.get_providers():
            raise RuntimeError(f'{provider} could not start: onnxruntime went on with {", ".join(session.get_providers())}')
        return session

    # first with every operator on the GPU; some models need the CPU for a few
    try:
        return start(True), True
    except Exception:
        return start(False), False


def nvidia():
    try:
        done = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return ''
    lines = done.stdout.strip().splitlines()
    return lines[0] if done.returncode == 0 and lines else ''


def serve(read, write, ort, np):
    """Answers requests until the input ends."""
    sessions = []

    def exactly(n):
        data = read.read(n)
        if len(data) != n:
            raise EOFError
        return data

    def request(words):
        if words[0] == 'hello':
            return f"{ort.__version__} {','.join(ort.get_available_providers())}", []
        if words[0] == 'gpu':
            return nvidia(), []
        if words[0] == 'load':
            model = exactly(int(words[2]))
            session, whole = sessions_of(ort, words[1], model)
            sessions.append(session)
            return f'{len(sessions) - 1} {int(whole)}', []
        if words[0] == 'unload':
            # (onnxruntime gives a session's memory back when the session is gone)
            sessions[int(words[1])] = None
            gc.collect()
            return '', []
        if words[0] == 'run':
            session = sessions[int(words[1])]
            feed = {}
            for i in session.get_inputs():
                kind = np.dtype(TYPES[i.type])
                feed[i.name] = np.frombuffer(exactly(i.shape[0] * kind.itemsize), dtype=kind)
            start = time.perf_counter()
            out = session.run(None, feed)
            seconds = time.perf_counter() - start
            return repr(seconds), [np.ascontiguousarray(x).astype(TYPES[o.type]).tobytes() for x, o in zip(out, session.get_outputs())]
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
            text = ' '.join(f'{type(e).__name__}: {e}'.split())
            write.write(f'error {text}\n'.encode())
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
        import onnxruntime as ort
        if hasattr(ort, 'preload_dlls') and 'CUDAExecutionProvider' in ort.get_available_providers():
            # the CUDA libraries that pip installed beside the package
            ort.preload_dlls()
    except Exception as e:
        write.write(f"error {' '.join(f'{type(e).__name__}: {e}'.split())}\n".encode())
        write.flush()
        return
    serve(sys.stdin.buffer, write, ort, np)


if __name__ == '__main__':
    main()
