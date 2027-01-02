"""Tests of the export helpers (python/dyne_export, issue #561).

    cd python && python -m unittest tests/test_dyne_export.py

The comparison rule and the operator table need numpy only. The export of a model made here (fixed shapes,
weights in a separate file, the check against the original, the record) needs onnx and onnxruntime and is
skipped without them, unless REQUIRE_ONNX=1. No model is downloaded and none is stored.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

try:
    import numpy as np
except ImportError:
    np = None
try:
    import onnx
    import onnxruntime
except ImportError:
    onnx = None

REQUIRED = os.environ.get('REQUIRE_ONNX') == '1'


@unittest.skipIf(np is None and not REQUIRED, 'numpy is not installed')
class Rule(unittest.TestCase):
    def test_the_rule_scales_with_the_expected_value_and_includes_the_bound(self):
        from dyne_export import reference

        self.assertEqual(reference.MODEL_FACTOR, 1e-4)
        self.assertTrue(reference.within(np.array([0.0001]), np.array([0.0]))[0])
        self.assertFalse(reference.within(np.array([0.00010001]), np.array([0.0]))[0])
        self.assertTrue(reference.within(np.array([1000.1]), np.array([1000.0]))[0])
        self.assertFalse(reference.within(np.array([1000.1002]), np.array([1000.0]))[0])
        # one element outside is enough to fail, and the worst ratio is reported
        ok, worst = reference.within(np.array([1.0, 2.0, 3.5]), np.array([1.0, 2.0, 3.0]))
        self.assertFalse(ok)
        self.assertAlmostEqual(worst, 0.125)

    def test_not_a_number_and_infinity_equal_only_themselves(self):
        from dyne_export import reference

        nan, inf = float('nan'), float('inf')
        self.assertTrue(reference.within(np.array([nan, inf]), np.array([nan, inf]))[0])
        for got, expected in (([nan], [1.0]), ([1.0], [nan]), ([inf], [-inf]), ([inf], [1e30]), ([1e30], [inf])):
            self.assertFalse(reference.within(np.array(got), np.array(expected))[0], (got, expected))
        self.assertFalse(reference.within(np.zeros((2, 3)), np.zeros((3, 2)))[0])

    def test_the_table_puts_operators_of_more_models_first(self):
        from dyne_export import table

        lines = table.table([('A', {'Add': 2, 'Conv': 9}), ('B', {'Add': 1, 'Relu': 30}), ('C', {'Add': 1, 'Conv': 1})])
        self.assertEqual([line.split('|')[1].strip() for line in lines[2:5]], ['Add', 'Conv', 'Relu'])
        self.assertEqual(lines[2], '| Add | 2 | 1 | 1 | 3 | 4 |')
        self.assertEqual(lines[4], '| Relu |  | 30 |  | 1 | 30 |')
        self.assertEqual(lines[-2], '| **nodes** | 11 | 31 | 2 | | |')


@unittest.skipIf(onnx is None and not REQUIRED, 'onnx or onnxruntime is not installed')
class Export(unittest.TestCase):
    def setUp(self):
        os.environ['DYNE_EXPORT_ANY_ORT'] = '1'  # the test is about the steps, not about the fixed version

    def model(self, path):
        """y = Relu(x W + b) with an open batch size, the weights stored as a list of numbers, and a Loop-free
        graph of three nodes."""
        from onnx import TensorProto, helper

        rng = np.random.default_rng(3)
        w = rng.standard_normal((6, 300)).astype(np.float32)
        b = rng.standard_normal((300,)).astype(np.float32)
        graph = helper.make_graph(
            [helper.make_node('MatMul', ['x', 'w'], ['m']), helper.make_node('Add', ['m', 'b'], ['s']), helper.make_node('Relu', ['s'], ['y'])],
            'small',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, ['batch', 6])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, ['batch', 300])],
            [helper.make_tensor('w', TensorProto.FLOAT, w.shape, w.ravel().tolist()), helper.make_tensor('b', TensorProto.FLOAT, b.shape, b.ravel().tolist())])
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
        m.ir_version = 8
        onnx.save(m, path)
        return w, b

    def test_an_export_fixes_shapes_moves_the_weights_out_checks_and_records(self):
        from dyne_export import common, from_onnx, reference

        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, 'published.onnx')
            w, b = self.model(source)
            out = os.path.join(tmp, 'out')
            record = from_onnx.export(source, out, 'small', 'test', {'x': [2, 6]}, seed=5)
            self.assertTrue(record['check']['passed'])
            self.assertEqual(record['inputs'], {'x': {'shape': [2, 6], 'dtype': 'float32'}})
            self.assertEqual(record['operators'], {'Add': 1, 'MatMul': 1, 'Relu': 1})
            self.assertEqual(record['opset'], {'ai.onnx': 17})
            self.assertEqual(record['check']['graph_optimization_level'], 'ORT_DISABLE_ALL')
            with open(os.path.join(out, 'export.json'), encoding='utf-8') as f:
                self.assertEqual(json.load(f), record)
            # the weights are in the separate file, the model file holds none
            self.assertEqual(os.path.getsize(os.path.join(out, common.WEIGHTS_FILE)), 4 * (6 * 300 + 300))
            self.assertEqual(record['weights_sha256'], common.sha256_file(os.path.join(out, common.WEIGHTS_FILE)))
            exported = onnx.load(os.path.join(out, 'model.onnx'), load_external_data=False)
            self.assertTrue(all(t.data_location == onnx.TensorProto.EXTERNAL and not t.raw_data and not t.float_data for t in exported.graph.initializer))
            self.assertEqual(common.input_shapes(exported), {'x': [2, 6]})
            # the recorded input and expected output are the model's own values
            x = reference.load_tensor(os.path.join(out, 'input_0.pb'))
            y = reference.load_tensor(os.path.join(out, 'expected_output_0.pb'))
            self.assertTrue(reference.within(y, np.maximum(x.astype(np.float64) @ w + b, 0))[0])
            self.assertEqual(common.run_onnx(os.path.join(out, 'model.onnx'), {'x': x})[0].tobytes(), y.tobytes())

    def test_an_export_that_changes_the_result_does_not_pass(self):
        from dyne_export import common, from_onnx

        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, 'published.onnx')
            self.model(source)
            out = os.path.join(tmp, 'out')
            record = from_onnx.export(source, out, 'small', 'test', {'x': [1, 6]})
            model = onnx.load(os.path.join(out, 'model.onnx'), load_external_data=False)
            feeds = common.seeded_feeds(model, 1)
            expected = [v + 0.01 for v in common.run_onnx(os.path.join(out, 'model.onnx'), feeds)]
            wrong = common.check_and_record(out, 'small', 'published.onnx', 'test', expected, feeds, 'a shifted copy')
            self.assertTrue(record['check']['passed'])
            self.assertFalse(wrong['check']['passed'])
            self.assertEqual(common.report(wrong), 1)

    def test_an_export_whose_check_is_skipped_says_so(self):
        from dyne_export import common, from_onnx

        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, 'published.onnx')
            self.model(source)
            out = os.path.join(tmp, 'out')
            from_onnx.export(source, out, 'small', 'test', {'x': [1, 6]})
            model = onnx.load(os.path.join(out, 'model.onnx'), load_external_data=False)
            feeds = common.seeded_feeds(model, 1)
            expected = common.run_onnx(os.path.join(out, 'model.onnx'), feeds)
            record = common.check_and_record(out, 'small', 'published.onnx', 'test', expected, feeds, 'the original', skip_check=True)
            self.assertIsNone(record['check']['passed'])
            self.assertEqual(record['check']['worst'], [])
            self.assertEqual(common.report(record), 2)
            # what a later comparison needs is there
            self.assertTrue(os.path.exists(os.path.join(out, 'input_0.pb')) and os.path.exists(os.path.join(out, 'expected_output_0.pb')))

    def test_a_model_run_in_pieces_gives_the_same_bytes(self):
        from dyne_export import common, from_onnx

        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, 'published.onnx')
            self.model(source)
            out = os.path.join(tmp, 'out')
            from_onnx.export(source, out, 'small', 'test', {'x': [2, 6]})
            path = os.path.join(out, 'model.onnx')
            feeds = common.seeded_feeds(onnx.load(path, load_external_data=False), 1)
            whole = common.run_onnx(path, feeds)
            # the MatMul's weight alone is above the first limit; the second holds both weights
            for limit, count in ((1, 2), (4 * (6 * 300 + 300), 1)):
                got, pieces = common.run_onnx_in_pieces(path, feeds, limit)
                self.assertEqual(pieces, count)
                self.assertEqual([v.tobytes() for v in got], [v.tobytes() for v in whole])
            record = common.check_and_record(out, 'small', 'published.onnx', 'test', whole, feeds, 'the original', piece_bytes=1)
            self.assertTrue(record['check']['passed'])
            self.assertIn('checked in 2 pieces', record['notes'][-1])
            self.assertFalse([f for f in os.listdir(out) if f.startswith('piece')])

    def test_the_list_of_parameters_has_what_was_learned_and_nothing_else(self):
        from onnx import TensorProto, helper, numpy_helper

        from dyne_export import common, parameters

        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(3)
            of = lambda *dims: rng.standard_normal(dims).astype(np.float32)
            w, b, turned, tied, gamma, places = of(3, 4), of(4), of(4, 5), of(4, 4), of(5), of(4)
            stored = {'m.w': w, 'b_1': b, 'onnx::MatMul_7': turned.T.copy(), 'places': places, 'start': np.zeros(4, np.float32),
                      'gamma': gamma, 'beta': np.zeros(5, np.float32), 'mean': of(5), 'var': np.abs(of(5)), 'to': np.array([1, 20], np.int64)}
            nodes = [helper.make_node('MatMul', ['x', 'm.w'], ['a']), helper.make_node('Add', ['a', 'b_1'], ['c']), helper.make_node('Mul', ['c', 'places'], ['d']),
                     helper.make_node('Add', ['d', 'start'], ['e']), helper.make_node('Gemm', ['e', 'onnx::MatMul_7'], ['f'], transB=1),
                     helper.make_node('BatchNormalization', ['f', 'gamma', 'beta', 'mean', 'var'], ['g']), helper.make_node('Reshape', ['g', 'to'], ['y'])]
            info = lambda name, dims: helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)
            graph = helper.make_graph(nodes, 'g', [info('x', [4, 3])], [info('y', [1, 20])], [numpy_helper.from_array(v, k) for k, v in stored.items()])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
            common.save_with_external_weights(model, tmp)
            # the original: one name kept, one tensor renamed, one turned round, one that the graph does not have, a bias of
            # zeros that kept its name and one that did not
            originals = {'m.w': w, 'm.b': b, 'm.v': turned, 'm.head': tied, 'gamma': gamma, 'beta': np.zeros(5, np.float32), 'm.zero': np.zeros(4, np.float32),
                         'other.beta': np.zeros(5, np.float32)}
            record = parameters.write(tmp, originals.items())
            with open(os.path.join(tmp, 'parameters.txt'), encoding='utf-8') as f:
                self.assertEqual(f.read().split('\n'), ['m.w', 'b_1', 'onnx::MatMul_7', 'gamma', 'beta', ''])
            self.assertEqual((record['tensors'], record['numbers'], record['other_tensors'], record['other_numbers']), (5, 12 + 4 + 20 + 5 + 5, 2, 8))
            self.assertEqual((record['not_in_the_graph_first'], record['unclear']), (['m.head', 'm.zero'], ['start']))
            self.assertEqual((record['equal_to_another'], record['equal_to_another_first']), (1, ['other.beta']))
            self.assertIn('NOT TOLD APART', parameters.line(record))
            # the same from a file of the original's weights
            path = os.path.join(tmp, 'original.npz')
            np.savez(path, **{'params:' + k: v for k, v in originals.items()}, step=np.array(3))
            self.assertEqual(parameters.write(tmp, parameters.read_originals(path, 'params:')), record)
            # (one of them in 16 bits, as checkpoints have them: the graph's is another number then)
            data, header = b'', {'__metadata__': {'format': 'pt'}}
            for name, v in originals.items():
                raw = (v.view('<u4') >> 16).astype('<u2').tobytes() if name == 'm.b' else v.tobytes()
                header['model.' + name] = {'dtype': 'BF16' if name == 'm.b' else 'F32', 'shape': list(v.shape), 'data_offsets': [len(data), len(data) + len(raw)]}
                data += raw
            path = os.path.join(tmp, 'original.safetensors')
            with open(path, 'wb') as f:
                text = json.dumps(header).encode()
                f.write(len(text).to_bytes(8, 'little') + text + data)
            read = dict(parameters.read_originals(path, 'model.m.', 'm.'))
            self.assertTrue(all(np.array_equal(read[k], v) for k, v in originals.items() if k.startswith('m.') and k != 'm.b'))
            self.assertTrue(np.array_equal(read['m.b'].view('<u4'), b.view('<u4') & 0xffff0000))
            self.assertEqual(parameters.write(tmp, read.items())['tensors'], 2)
            with self.assertRaises(ValueError):
                parameters.write(tmp, [('other', of(2, 2))])
            # a model published as ONNX: everything but the statistics, if their number is the model's
            self.assertEqual(parameters.published(model, 54), ['m.w', 'b_1', 'onnx::MatMul_7', 'places', 'start', 'gamma', 'beta'])
            with self.assertRaises(ValueError):
                parameters.published(model, 53)

    def test_onnx_runtime_gets_one_thread_where_it_would_lose_terms(self):
        from onnx import TensorProto, helper

        from dyne_export import common, from_onnx, reference

        n, rows, width = 100_000, 1_000, 64
        made, real = [], onnxruntime.InferenceSession

        def session(model, sess_options=None, **more):
            made.append((sess_options.intra_op_num_threads, sess_options.inter_op_num_threads))
            return real(model, sess_options, **more)

        def scatter(path, **reduction):
            info = lambda name, kind, dims: helper.make_tensor_value_info(name, kind, dims)
            graph = helper.make_graph([helper.make_node('ScatterND', ['d', 'i', 'u'], ['y'], **reduction)], 'g',
                                      [info('d', TensorProto.FLOAT, [rows, width]), info('i', TensorProto.INT64, [n, 1]), info('u', TensorProto.FLOAT, [n, width])], [info('y', TensorProto.FLOAT, [rows, width])])
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)], ir_version=9), path)
            return path

        with tempfile.TemporaryDirectory() as tmp:
            adds = scatter(os.path.join(tmp, 'adds.onnx'), reduction='add')
            onnxruntime.InferenceSession = session
            try:
                # rows in no order, each of them many times: whole numbers, so the sums are exact
                rng = np.random.default_rng(1)
                at, terms = rng.integers(0, rows, n), rng.integers(1, 9, (n, width)).astype(np.float32)
                want = np.zeros((rows, width), np.float32)
                np.add.at(want, at, terms)
                for _ in range(5):
                    got = common.run_onnx(adds, {'d': np.zeros((rows, width), np.float32), 'i': at[:, None], 'u': terms})[0]
                    self.assertTrue(np.array_equal(got, want))
                small = os.path.join(tmp, 'small.onnx')
                self.model(small)
                reference.reference(small, os.path.join(tmp, 'ref'), shapes={'x': [2, 6]}, any_version=True)
                from_onnx.export(small, os.path.join(tmp, 'out'), 'small', 'test', {'x': [2, 6]}, fold_constants=True)
            finally:
                onnxruntime.InferenceSession = real
        self.assertGreaterEqual(len(made), 9)
        self.assertEqual(set(made), {(1, 1)})

    def test_no_script_leaves_the_threads_of_onnx_runtime_open(self):
        # a session without the setting takes all the computer's threads
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
        seen = 0
        for folder in ('python/dyne', 'python/dyne_export', 'scripts', 'crates/dyne-split/src'):
            for name in sorted(os.listdir(os.path.join(root, folder))):
                if name.endswith('.py'):
                    with open(os.path.join(root, folder, name), encoding='utf-8') as f:
                        text = f.read()
                    if 'InferenceSession(' in text:
                        seen += 1
                        self.assertIn('intra_op_num_threads', text, name)
                        self.assertNotRegex(text, r'InferenceSession\([^,()]*,\s*providers', name)
        self.assertGreaterEqual(seen, 8)

    def test_an_open_dimension_left_open_and_sixteen_bit_weights(self):
        from dyne_export import common
        from onnx import TensorProto, numpy_helper

        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, 'published.onnx')
            self.model(source)
            with self.assertRaises(ValueError):
                common.fix_input_shapes(onnx.load(source), {})
            with self.assertRaises(ValueError):
                common.fix_input_shapes(onnx.load(source), {'x': [1, 2, 3]})
            m = onnx.load(source)
            half = np.array([0.5, -1.25, 3.0], dtype=np.float16)
            m.graph.initializer.append(numpy_helper.from_array(half, 'half'))
            self.assertEqual(common.float16_left(m), ['half'])
            self.assertEqual(common.widen_float16(m), 1)
            self.assertEqual(common.float16_left(m), [])
            widened = [t for t in m.graph.initializer if t.name == 'half'][0]
            self.assertEqual(widened.data_type, TensorProto.FLOAT)
            self.assertEqual(numpy_helper.to_array(widened).tolist(), [0.5, -1.25, 3.0])


@unittest.skipIf(np is None and not REQUIRED, 'numpy is not installed')
class Pairs(unittest.TestCase):
    def test_the_rows_are_written_as_one_32_bit_array_and_the_last_eighth_is_set_aside(self):
        from dyne_export import pairs

        self.assertEqual([pairs.held_out_count(n) for n in (2, 8, 15, 64)], [1, 1, 1, 8])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'pairs.npy')
            shape, digest = pairs.write_pairs(path, iter([np.arange(3.0), np.ones(3)]))
            table = np.load(path)
            self.assertEqual((shape, len(digest), table.dtype.str), ((2, 3), 64, '<f4'))
            self.assertEqual(table.tolist(), [[0, 1, 2], [1, 1, 1]])
            with self.assertRaises(SystemExit):
                pairs.write_pairs(path, [np.array([np.nan])])

    def test_the_places_of_a_robot_s_model_are_patches_and_joints(self):
        from dyne_export import smolvla_pairs

        # 2 cameras of 16 x 32 pixels, 3 words, a state of 4, 2 steps of 4 values, 3 joints in a row
        places, elements = smolvla_pairs.declaration(2, 16, 32, 3, 4, 2, 4, 3, [(0, 1), (1, 2)])
        self.assertEqual(places.count('place '), 2 * 2 + 3)
        self.assertEqual([line for line in places.splitlines() if line.startswith('edge')], ['edge 0 1', 'edge 2 3', 'edge 4 5', 'edge 5 6'])
        lines = [line.split('#')[0].split() for line in elements.splitlines()]
        self.assertEqual(lines[1], ['input', 'image', '3', '16', '32', '16', '2'])

        def count(w):
            n = [int(v) for v in w[2:]]
            return n[0] * n[1] * n[2] if w[1] == 'image' else n[1] * n[2] if w[1] == 'places' else n[0]

        self.assertEqual(sum(count(w) for w in lines if w[0] == 'input'), 2 * 3 * 16 * 32 + 3 + 3 + 4 + 8 + 1)
        self.assertEqual(sum(count(w) for w in lines if w[0] == 'output'), 8)
        with self.assertRaises(ValueError):
            smolvla_pairs.declaration(1, 16, 16, 3, 4, 2, 4, 3, [(0, 3)])

    def test_the_places_of_a_model_with_a_grid_and_a_mesh_are_numbered_grid_first(self):
        from dyne_export import graphcast

        grid = graphcast.grid_positions([-90, 0], [0, 90])
        np.testing.assert_allclose(grid, [[0, 0, -1], [0, 0, -1], [1, 0, 0], [0, 1, 0]], atol=1e-15)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'places.txt')
            graphcast.write_all_places(grid, np.array([[0.0, 0.0, 1.0]]), path)
            with open(path) as f:
                lines = f.read().splitlines()
        self.assertEqual((len(lines), lines[2].split()[:2], lines[4]), (5, ['place', '2'], 'place 4 0.0 0.0 1.0'))

    def test_the_accuracy_of_forecasts_is_counted_by_place_and_by_kind(self):
        from dyne_export import graphcast_accuracy as g

        self.assertEqual((len(g.COLUMNS), len(g.KINDS), len(g.SHORT)), (83, 11, 11))
        times = g.starts('2016-01-05T00', 160 * 24 + 6, 16)
        self.assertEqual((str(times[1]), str(times[15])), ('2016-06-13T06', '2022-08-04T18'))
        # a plane over latitude stays one, and a wave over longitude goes around the globe
        lat, lon = np.linspace(-90, 90, 121), np.arange(240) * 1.5
        got = g.to_grid(lat[:, None] + np.where(lon < 180, lon, 360 - lon)[None], lat, lon)
        want = np.arange(-90, 91.0)[:, None] + np.minimum(np.arange(360.0), 360 - np.arange(360.0))[None]
        self.assertEqual(got.shape, (181, 360))
        np.testing.assert_allclose(got, want, atol=1e-9)
        # a ring of 8 places in two parts: the cuts are between 3 and 4 and between 7 and 0
        ring = [(k, (k + 1) % 8) for k in range(8)]
        steps = g.steps_from_cut(np.array([0] * 4 + [1] * 4), ring + [(b, a) for a, b in ring])
        self.assertEqual(steps.tolist(), [1, 2, 2, 1, 1, 2, 2, 1])
        # the levels of a kind count equally
        squares = np.zeros(83)
        squares[g.COLUMNS.index(('geopotential', 7))] = 13.0
        squares[g.COLUMNS.index(('2m_temperature', None))] = 4.0
        kinds = dict(zip(g.KINDS, g.kinds_of(squares)))
        self.assertEqual((kinds['geopotential'], kinds['2m_temperature'], kinds['temperature']), (1.0, 2.0, 0.0))

    def test_a_controller_learns_from_the_states_it_comes_to(self):
        if onnx is None or os.name == 'nt':
            self.skipTest('needs onnx and onnxruntime, and a system that reports the processor time of child processes')
        import dyne

        try:
            binary = dyne.binary()
        except dyne.DyneError as e:
            self.skipTest(str(e))
        sys.path.insert(0, os.path.dirname(__file__))
        import balancing_body
        from dyne_export import imitate

        with tempfile.TemporaryDirectory() as d:
            at = lambda name: os.path.join(d, name)
            for name, text in zip(('limbs.txt', 'body.xml'), balancing_body.limbs()):
                with open(at(name), 'w') as f:
                    f.write(text)
            balancing_body.controller(at('c.onnx'))

            more = ['--width', '16', '--summary-dim', '4', '--message-dim', '4']

            def run(out, *options, more=more):
                given = ['--dyne', binary, '--model', at('c.onnx'), '--limbs-file', at('limbs.txt'), '--devices', '5', '--body', 'balancing_body:Body', '--out', at(out), '--steps', '60', '--rolls', '2', '--first-rolls', '2']
                with contextlib.redirect_stdout(io.StringIO()) as said, contextlib.redirect_stderr(io.StringIO()):
                    imitate.main([*given, *options, '--', *more])
                return json.loads(said.getvalue().splitlines()[-1])

            # (a few steps only: the body falls, and the states on the way there are in the data of the next round)
            whole = run('whole', '--max-rounds', '3')
            self.assertGreater(whole['alone']['score'], 0)
            rounds = [np.load(at(f'whole/rolls-{k:04}.npy')) for k in range(4)]
            self.assertEqual(rounds[0].shape, (800, 26 + 12 + 12))
            teacher, inputs = imitate.original(at('c.onnx'))
            for row in rounds[1][:5]:
                np.testing.assert_array_equal(teacher(row[:inputs]), row[inputs:])
            # stopped after a round and gone on with: the same states and the same models
            run('parts', '--max-rounds', '1')
            again = run('parts', '--max-rounds', '3')
            self.assertEqual(again['alone'], whole['alone'])
            self.assertEqual(os.path.basename(again['model']), os.path.basename(whole['model']))
            for k in range(4):
                np.testing.assert_array_equal(np.load(at(f'parts/rolls-{k:04}.npy')), rounds[k])
            # no time left: nothing is trained, and what was spent is kept
            with open(at('whole/spent.json')) as f:
                spent = json.load(f)['cpu_seconds']
            self.assertGreater(spent, 0)
            run('whole', '--max-rounds', '5', '--max-cpu-hours', str(spent / 7200))
            self.assertFalse(os.path.exists(at('whole/rolls-0004.npy')))
            # on late and lost messages: the states stay in their order, with the lengths of the rolls
            given = more + ['--late-steps', '0,1', '--lost-shares', '0,0.1']
            run('late', '--max-rounds', '1', more=given)
            np.testing.assert_array_equal(np.load(at('late/pairs.npy')), rounds[0])
            with open(at('late/pairs.npy.lengths')) as f:
                self.assertEqual(f.read().split(), ['400', '400'])

    def test_images_give_crops_and_the_set_aside_rows_come_from_the_other_directory(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('Pillow is not installed')
        from dyne_export import pairs

        with tempfile.TemporaryDirectory() as tmp:
            for name, value in (('a', 0), ('b', 255)):
                os.mkdir(os.path.join(tmp, name))
                Image.new('RGB', (40, 30), (value,) * 3).save(os.path.join(tmp, name, 'x.png'))
            rows = list(pairs.image_samples([1, 1, 3, 14, 28], os.path.join(tmp, 'a'), os.path.join(tmp, 'b'), 16, 1))
        self.assertEqual({r.shape for r in rows}, {(1, 1, 3, 14, 28)})
        self.assertTrue(all(r.max() < 0 for r in rows[:14]) and all(r.min() > 0 for r in rows[14:]))

    def test_a_served_function_describes_itself_and_answers_every_sample(self):
        code = ("import numpy as np; from dyne_export.serve import serve; "
                "serve([('x', [2, 2], np.float32), ('w', [1], np.int64)], [('y', [3], np.float32)], lambda v: [np.append(v[0].sum(0), v[1])])")
        samples = np.array([[1, 2, 3, 4, 7], [0.5, 0, 0, 0, 1]], '<f8')
        env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), '..'))
        out = subprocess.run([sys.executable, '-c', code], input=samples.tobytes(), capture_output=True, check=True, env=env).stdout
        line, answers = out.split(b'\n', 1)
        self.assertEqual(json.loads(line), {'inputs': [{'name': 'x', 'elements': 4, 'whole': False}, {'name': 'w', 'elements': 1, 'whole': True}],
                                            'outputs': [{'name': 'y', 'elements': 3, 'whole': False}]})
        np.testing.assert_array_equal(np.frombuffer(answers, '<f8'), [4, 6, 7, 0.5, 0, 1])
        # with a folder to keep the answers in, a second start computes nothing and answers the same
        with tempfile.TemporaryDirectory() as keep:
            first = code.replace('])])', f"])], {keep!r})")
            second = first.replace('np.append(v[0].sum(0), v[1])', '1 // 0')
            for c in (first, second):
                again = subprocess.run([sys.executable, '-c', c], input=samples.tobytes(), capture_output=True, check=True, env=env).stdout
                self.assertEqual(again, out)

    def test_a_scatter_with_a_reduction_is_found_in_a_branch_too(self):
        try:
            from onnx import TensorProto as T, helper as h
        except ImportError:
            self.skipTest('needs onnx')
        from dyne_export.serve import adds_by_scatter
        value = lambda name, kind, dims: h.make_tensor_value_info(name, kind, dims)

        def model(inside, **reduction):
            scatter = h.make_node('ScatterND', ['x', 'i', 'u'], ['r'], **reduction)
            other = h.make_node('Identity', ['x'], ['r'])
            branch = lambda n: h.make_graph([n], 'b', [], [value('r', T.FLOAT, [4])])
            node = h.make_node('If', ['c'], ['y'], then_branch=branch(scatter), else_branch=branch(other)) if inside else h.make_node('ScatterND', ['x', 'i', 'u'], ['y'], **reduction)
            inputs = [value('c', T.BOOL, []), value('x', T.FLOAT, [4]), value('i', T.INT64, [2, 1]), value('u', T.FLOAT, [2])]
            return h.make_model(h.make_graph([node], 'g', inputs, [value('y', T.FLOAT, [4])])).SerializeToString()

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'm.onnx')
            for inside in (False, True):
                for reduction in ({}, {'reduction': 'add'}):
                    with open(path, 'wb') as f:
                        f.write(model(inside, **reduction))
                    self.assertEqual(adds_by_scatter(path), bool(reduction))


if __name__ == '__main__':
    unittest.main()
