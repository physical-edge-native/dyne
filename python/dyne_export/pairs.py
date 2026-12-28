"""Recorded pairs of an exported model's inputs and outputs, for Dyne's conversion into small models that talk
only to their neighbours (issue #561).

    python -m dyne_export.pairs --model exported/da3-small/model.onnx --out da3-pairs.npy \
        --images train-images/ --held-out-images other-images/ --samples 64 [--seed 1]
    python -m dyne_export.pairs --model exported/x/model.onnx --out x-pairs.npy --seeded 64

The model is run in ONNX Runtime (CPU, graph optimisations off, one thread) on every sample. The output is one
NumPy array file, 32-bit floating point, one row per sample: the elements of the model's inputs in order, then
the elements of its outputs in order. Dyne trains on the first rows and measures on the last eighth, which it
never trains on; with `--held-out-images` those rows come from the images of the second directory only.

`--images`: the model has one input `(..., 3, H, W)`; a sample is a random square crop of a random image, resized
to H x W, with the usual normalisation of colours (mean 0.485, 0.456, 0.406 and deviation 0.229, 0.224, 0.225
of values in [0, 1]). Needs Pillow. `--seeded`: standard normal inputs from a seed.

The pairs are made from the model's weights: weights under a non-commercial licence give pairs under the same
terms, which are not to be passed on.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import hashlib
import os
import sys

MEAN = (0.485, 0.456, 0.406)
DEVIATION = (0.229, 0.224, 0.225)


def held_out_count(samples):
    """How many of the last rows Dyne sets aside for the measure."""
    return max(1, samples // 8)


def image_files(directory):
    names = sorted(n for n in os.listdir(directory) if n.lower().endswith(('.png', '.jpg', '.jpeg')))
    if not names:
        sys.exit(f'no .png or .jpg image in {directory}')
    return [os.path.join(directory, n) for n in names]


def crop(image, rng, height, width):
    """A random square of at least half the image's shorter side as a normalised (3, height, width) array."""
    import numpy as np
    from PIL import Image

    short = min(image.size)
    side = int(rng.integers(max(1, short // 2), short + 1))
    left = int(rng.integers(0, image.size[0] - side + 1))
    top = int(rng.integers(0, image.size[1] - side + 1))
    piece = image.resize((width, height), Image.Resampling.BICUBIC, box=(left, top, left + side, top + side))
    values = np.asarray(piece, dtype=np.float32) / 255.0
    values = (values - np.asarray(MEAN, dtype=np.float32)) / np.asarray(DEVIATION, dtype=np.float32)
    return values.transpose(2, 0, 1)


def image_samples(shape, directory, held_out_directory, samples, seed):
    """`samples` inputs of the given shape (..., 3, H, W); the rows Dyne sets aside come from the second
    directory, if one is given."""
    import numpy as np
    from PIL import Image

    if len(shape) < 3 or shape[-3] != 3:
        sys.exit(f'--images needs an input of shape (..., 3, height, width), not {list(shape)}')
    rng = np.random.default_rng(seed)

    def load(d):
        return [Image.open(p).convert('RGB') for p in image_files(d)]

    train = load(directory)
    held = load(held_out_directory) if held_out_directory else train
    first_held = samples - held_out_count(samples)
    views = int(np.prod(shape[:-3], dtype=np.int64))
    for k in range(samples):
        images = train if k < first_held else held
        yield np.stack([crop(images[int(rng.integers(len(images)))], rng, *shape[-2:]) for _ in range(views)]).reshape(shape)


def write_pairs(path, rows):
    """Writes the rows (1-D arrays of one length) as one two-dimensional 32-bit array; returns its shape and
    the file's SHA-256."""
    import numpy as np

    table = np.stack([np.asarray(r, dtype='<f4') for r in rows])
    if not np.isfinite(table).all():
        sys.exit('a value of the pairs is not finite')
    with open(path, 'wb') as f:
        np.save(f, table)
    with open(path, 'rb') as f:
        return table.shape, hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(f.read()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='model.onnx with fixed input shapes')
    p.add_argument('--out', required=True, help='the .npy file to write')
    p.add_argument('--images', help='directory of images to cut the inputs from')
    p.add_argument('--held-out-images', help='directory of other images for the rows Dyne measures on')
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--seeded', type=int, help='this many standard normal inputs instead of images')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    if bool(a.images) == bool(a.seeded):
        sys.exit('give --images DIR or --seeded N')

    import numpy as np
    import onnx
    import onnxruntime as ort

    from . import common

    model = onnx.load(a.model, load_external_data=False)
    shapes = common.input_shapes(model)
    if a.images:
        if len(shapes) != 1:
            sys.exit(f'--images is for a model of one input; this one has {list(shapes)}')
        (name, shape), = shapes.items()
        feeds = ({name: x} for x in image_samples(shape, a.images, a.held_out_images, a.samples, a.seed))
    else:
        feeds = (common.seeded_feeds(model, a.seed + k) for k in range(a.seeded))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(a.model, sess_options=options, providers=['CPUExecutionProvider'])

    def rows():
        for feed in feeds:
            outputs = session.run(None, feed)
            yield np.concatenate([np.asarray(v, dtype=np.float32).ravel() for v in [feed[n] for n in shapes] + outputs])

    shape, digest = write_pairs(a.out, rows())
    print(f'{a.out}: {shape[0]} samples of {shape[1]} numbers, the last {held_out_count(shape[0])} for the measure; sha256 {digest}')


if __name__ == '__main__':
    main()
