"""The export of a model that its authors already publish as ONNX (issue #561): the shared steps.

Such a file needs no framework: the "original" the export is checked against is the published file itself, run
in ONNX Runtime with the same input. What changes is the form: fixed input shapes and the weights in a separate
file. With `fold_constants`, ONNX Runtime's own basic graph optimisation (an existing tool) is run once on the
fixed-shape model and its result is exported: it computes ahead what depends only on the now fixed shapes
(`Shape` and what hangs on it) and also merges some neighbouring operators, so the operator count changes.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import os
import tempfile

from . import common, parameters


def export(source, out_dir, name, version, shapes, int_ranges=None, seed=1, fold_constants=False, notes=(), learned=None):
    """`learned`: how many numbers of the published model are parameters; with it the list of them is written."""
    import onnx
    import onnxruntime as ort

    original = onnx.load(source)
    widened = common.widen_float16(original)
    names = None if learned is None else parameters.published(original, learned)
    model = common.fix_input_shapes(original, shapes)
    feeds = common.seeded_feeds(model, seed, int_ranges)
    # the original, as published, on the same input (its open dimensions take the fixed sizes)
    expected = common.run_onnx(source, feeds)
    notes = list(notes)
    if widened:
        notes.append(f'{widened} initializers widened from 16 to 32 bits')
    if fold_constants:
        with tempfile.TemporaryDirectory() as tmp:
            fixed = os.path.join(tmp, 'fixed.onnx')
            folded = os.path.join(tmp, 'folded.onnx')
            onnx.save(model, fixed)
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            options.optimized_model_filepath = folded
            # with more threads a ScatterND with a reduction that is computed ahead would lose terms
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            ort.InferenceSession(fixed, sess_options=options, providers=['CPUExecutionProvider'])
            model = onnx.load(folded)
        notes.append(f'constants folded by onnxruntime {ort.__version__} (ORT_ENABLE_BASIC) after the shapes were fixed')
    common.save_with_external_weights(model, out_dir)
    return common.check_and_record(out_dir, name, os.path.basename(source), version, expected, feeds,
                                   'the published ONNX file in ONNX Runtime', notes,
                                   parameters=None if names is None else parameters.write_named(out_dir, names))
