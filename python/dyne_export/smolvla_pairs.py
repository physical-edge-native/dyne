"""Recorded pairs of the one denoising step of SmolVLA or pi0, with the places of its elements, for Dyne's conversion into
small models that talk only to their neighbours (issue #561).

    python -m dyne_export.smolvla_pairs --model exported/smolvla/model.onnx --out smolvla-pairs --images DIR \
        --held-out-images DIR2 --joints 6 --body 0-1,1-2,2-3,3-4,4-5 [--samples 40] [--seed 1]

    python -m dyne_export.smolvla_pairs --pi0-checkpoint pi0_base-dir --out pi0-pairs …the same options…

The model is the one `dyne_export.smolvla` writes, or, with `--pi0-checkpoint`, pi0 itself, run in PyTorch with its
weights mapped from the file (see `dyne_export.pi0`: ONNX Runtime needs more memory for it). The places are

- one per patch of 16 x 16 pixels (pi0: 14 x 14) of every camera image, joined to the patches next to it in the same image;
- one per joint of the robot, `--joints` of them, joined as `--body` says. **The checkpoint does not say which
  number belongs to which joint, nor how the joints are connected: that is the caller's declaration.** Joint j
  holds value j of the state and value j of the action at every time step; it gives value j of the velocity at
  every time step. The action part of the model works on one token per time step, so a joint is not a token.

Everything else has no place: the words, their mask, the time of the denoising step, and the values that only
fill the state and the actions up to the model's width.

Written under --out: `pairs.npy` (see `dyne_export.pairs`), `places.txt`, `elements.txt`. The images are random
crops of the given images, scaled to [-1, 1]; state, noisy actions and time are drawn from a seed, and so are the
words' numbers. **These are not a robot's observations**: they show that the conversion runs, not how good it is.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import os
import sys

from . import common, pairs

PATCH, PI0_PATCH = 16, 14


def declaration(cameras, height, width, tokens, state, steps, action, joints, body, patch=PATCH):
    """The texts of places.txt and elements.txt."""
    rows, across = height // patch, width // patch
    places, edges = [], []
    for c in range(cameras):
        for y in range(rows):
            for x in range(across):
                k = len(places)
                places.append((x, y, 100 * c))
                if x + 1 < across:
                    edges.append((k, k + 1))
                if y + 1 < rows:
                    edges.append((k, k + across))
    first = len(places)
    # the joints lie beside the pictures; their order along the line is all their positions say
    places += [(j, 0, -100) for j in range(joints)]
    for a, b in body:
        if not (0 <= a < joints and 0 <= b < joints):
            raise ValueError(f'--body joins {a} and {b}, and there are {joints} joints')
        edges.append((first + a, first + b))
    text = ''.join(f'place {k} {x} {y} {z}\n' for k, (x, y, z) in enumerate(places)) + ''.join(f'edge {a} {b}\n' for a, b in edges)

    def by_joint(side, width_, what):
        fill = f'{side} none {width_ - joints}\n' if width_ > joints else ''
        return f'{side} places {first} {joints} 1  # {what}\n' + fill

    lines = [f'input image 3 {height} {width} {patch} {c * rows * across}  # camera {c}\n' for c in range(cameras)]
    lines += [f'input none {tokens}  # words\n', f'input none {tokens}  # their mask\n', by_joint('input', state, 'state')]
    lines += [by_joint('input', action, f'x_t, step {k}') for k in range(steps)]
    lines += ['input none 1  # time\n']
    lines += [by_joint('output', action, f'v_t, step {k}') for k in range(steps)]
    return text, ''.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', help='model.onnx written by dyne_export.smolvla')
    p.add_argument('--pi0-checkpoint', help='directory with config.json and model.safetensors of pi0')
    p.add_argument('--out', required=True)
    p.add_argument('--images', required=True)
    p.add_argument('--held-out-images')
    p.add_argument('--joints', type=int, required=True)
    p.add_argument('--body', required=True, help='the connected joints, for example 0-1,1-2')
    p.add_argument('--samples', type=int, default=40)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    body = [tuple(int(v) for v in e.split('-')) for e in a.body.split(',')]

    if bool(a.model) == bool(a.pi0_checkpoint):
        sys.exit('give --model or --pi0-checkpoint')

    import numpy as np

    if a.model:
        import onnx

        shapes = common.input_shapes(onnx.load(a.model, load_external_data=False))
        session = common.open_session(a.model)

        def step(feed):
            return session.run(None, feed)[0]
    else:
        import torch

        from . import pi0

        pi0.limit_memory(11)
        module, cfg, cameras, _ = pi0.one_denoising_step(a.pi0_checkpoint)
        shapes = {'images': [1, cameras, 3, *cfg.image_resolution], 'lang_tokens': [1, cfg.tokenizer_max_length], 'lang_mask': [1, cfg.tokenizer_max_length],
                  'state': [1, cfg.max_state_dim], 'x_t': [1, cfg.chunk_size, cfg.max_action_dim], 'timestep': [1]}

        def step(feed):
            with torch.no_grad():
                return module(*(torch.from_numpy(feed[n]) for n in shapes)).numpy()
    names = ['images', 'lang_tokens', 'lang_mask', 'state', 'x_t', 'timestep']
    if list(shapes) != names:
        sys.exit(f'the model has the inputs {list(shapes)}, not {names}')
    _, cameras, _, height, width = shapes['images']
    tokens, state, steps, action = shapes['lang_tokens'][1], shapes['state'][1], *shapes['x_t'][1:]
    places, elements = declaration(cameras, height, width, tokens, state, steps, action, a.joints, body, PATCH if a.model else PI0_PATCH)
    os.makedirs(a.out, exist_ok=True)
    for name, text in (('places.txt', places), ('elements.txt', elements)):
        with open(os.path.join(a.out, name), 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
    rng = np.random.default_rng(a.seed)
    mean, deviation = (np.asarray(v, dtype=np.float32).reshape(3, 1, 1) for v in (pairs.MEAN, pairs.DEVIATION))

    def rows():
        for k, image in enumerate(pairs.image_samples(shapes['images'], a.images, a.held_out_images, a.samples, a.seed)):
            real = int(rng.integers(4, tokens + 1))
            feed = {
                'images': ((image * deviation + mean) * 2 - 1).astype(np.float32),
                'lang_tokens': np.where(np.arange(tokens) < real, rng.integers(1000, 30000, tokens), 0).astype(np.int64)[None],
                'lang_mask': (np.arange(tokens) < real)[None],
                'state': np.where(np.arange(state) < a.joints, rng.standard_normal(state), 0).astype(np.float32)[None],
                'x_t': rng.standard_normal((1, steps, action)).astype(np.float32),
                'timestep': rng.uniform(0, 1, 1).astype(np.float32),
            }
            v = step(feed)
            print(f'sample {k}: velocity deviation {v[..., :a.joints].std():.3f}', flush=True)
            yield np.concatenate([np.asarray(feed[n], dtype=np.float32).ravel() for n in names] + [v.ravel()])

    shape, digest = pairs.write_pairs(os.path.join(a.out, 'pairs.npy'), rows())
    print(f'{shape[0]} pairs of {shape[1]} numbers, the last {pairs.held_out_count(shape[0])} for the measure; sha256 {digest}')


if __name__ == '__main__':
    main()
