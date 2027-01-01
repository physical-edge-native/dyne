"""The choice of ONNX Runtime's provider in src/ort_worker.py, with a stand-in for onnxruntime: what a GPU would do that
the cloud does not have (issue #569). Standard library only.

    python3 crates/dyne-gpu/tests/test_ort_worker.py

Written by an AI assistant (Claude Code), 2027-01-01.
"""
import importlib.util
import io
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('ort_worker', os.path.join(HERE, '..', 'src', 'ort_worker.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class Options:
    def __init__(self):
        self.entries = {}

    def add_session_config_entry(self, key, value):
        self.entries[key] = value


class Ort:
    """onnxruntime with CUDA. `starts`: whether the provider starts; `whole`: whether it has every operator."""
    __version__ = '1.29.0'
    SessionOptions = Options

    class ExecutionMode:
        ORT_SEQUENTIAL = 0

    def __init__(self, starts=True, whole=True, available=('CUDAExecutionProvider', 'CPUExecutionProvider')):
        self.starts, self.whole, self.available, self.asked = starts, whole, list(available), []

    def get_available_providers(self):
        return self.available

    def InferenceSession(self, model, options, providers):  # noqa: N802 (onnxruntime's name)
        name = providers[0][0]
        strict = options.entries.get('session.disable_cpu_ep_fallback') == '1'
        self.asked.append((providers[0], strict))
        if strict and not (self.starts and self.whole):
            raise RuntimeError('some nodes are on the CPU')
        used = [name, 'CPUExecutionProvider'] if self.starts else ['CPUExecutionProvider']

        class Session:
            def get_providers(self):
                return used
        return Session()


class Choice(unittest.TestCase):
    def test_a_gpu_that_computes_everything(self):
        ort = Ort()
        self.assertTrue(worker.sessions_of(ort, 'CUDAExecutionProvider', b'')[1])
        # no reduced precision, and no operator on the CPU unnoticed
        self.assertEqual(ort.asked, [(('CUDAExecutionProvider', {'use_tf32': '0'}), True)])

    def test_a_gpu_without_some_operators_is_used_and_reported(self):
        self.assertFalse(worker.sessions_of(Ort(whole=False), 'CUDAExecutionProvider', b'')[1])

    def test_a_provider_that_does_not_start_is_an_error(self):
        # onnxruntime itself only prints a warning and goes on with the CPU
        with self.assertRaisesRegex(RuntimeError, 'could not start: onnxruntime went on with CPUExecutionProvider'):
            worker.sessions_of(Ort(starts=False), 'CUDAExecutionProvider', b'')

    def test_a_package_without_the_provider_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, 'DmlExecutionProvider is not in this onnxruntime package'):
            worker.sessions_of(Ort(), 'DmlExecutionProvider', b'')

    def test_directml_gets_the_options_it_asks_for(self):
        ort = Ort(available=['DmlExecutionProvider', 'CPUExecutionProvider'])
        seen = []
        start = ort.InferenceSession
        ort.InferenceSession = lambda model, options, providers: seen.append(options) or start(model, options, providers)
        worker.sessions_of(ort, 'DmlExecutionProvider', b'')
        self.assertEqual((seen[0].enable_mem_pattern, seen[0].execution_mode), (False, 0))

    def test_an_error_is_an_answer_and_the_next_request_is_read(self):
        out = io.BytesIO()
        worker.serve(io.BytesIO(b'load DmlExecutionProvider 3\nabchello\n'), out, Ort(), None)
        first, second = out.getvalue().decode().splitlines()
        self.assertTrue(first.startswith('error RuntimeError: DmlExecutionProvider'))
        self.assertEqual(second, 'ok 1.29.0 CUDAExecutionProvider,CPUExecutionProvider')


if __name__ == '__main__':
    unittest.main()
