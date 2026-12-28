"""Recorded pairs at the two ends of GraphCast's message passing on the mesh, for Dyne's conversion into small
models that talk only to their neighbours (issue #561).

    python -m dyne_export.graphcast_processor --code graphcast-checkout --checkpoint params.npz \
        --example source-era5_..._res-1.0_levels-13_steps-12.nc --stats stats-dir --out exported/graphcast-processor

What to download, the versions and the licence are as in `dyne_export.graphcast`. **The weights are published for
non-commercial use: the pairs are made from them and are not to be passed on, nor is a model trained on them.**

GraphCast's inputs and outputs are per grid point; its mesh is inside, between an encoder and a decoder. What is
recorded here is the part whose places are the mesh vertices: the state of every vertex as the encoder gives it,
and the state after the message-passing steps on the mesh, before the decoder reads it. Encoder and decoder stay
as they are, outside the converted part.

One pair per window of three consecutive times of the example dataset (two input times, one target time, whose
forcings the model reads): a dataset of N steps gives N pairs, all of real states. Written under --out:

- `pairs.npy`: 32-bit, one row per pair: (vertices x width) numbers in, then as many out;
- `mesh_places.txt`: the vertices and the edges of the mesh (no weights in it);
- `elements.txt`: every vertex holds `width` consecutive elements.

`--width W` keeps the first W of each vertex's 512 values (in and out), for a measurement on a slice. A slice is
not the model's state: a result on it is a measurement of the procedure, not a conversion of GraphCast.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import dataclasses
import os
import sys

from . import graphcast as whole
from . import pairs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--code', required=True, help='checkout of the reference code (tag v0.1.1)')
    p.add_argument('--checkpoint', required=True, help='the params .npz')
    p.add_argument('--example', required=True, help='an example dataset .nc of the same resolution and levels')
    p.add_argument('--stats', required=True, help='directory with mean_by_level.nc and stddev_by_level.nc')
    p.add_argument('--out', required=True)
    p.add_argument('--pairs', type=int, help='at most this many pairs')
    p.add_argument('--width', type=int, help="only the first WIDTH values of every vertex (a slice; see above)")
    a = p.parse_args()
    sys.path.insert(0, a.code)  # only the model's definition is imported from the checkout

    import haiku as hk
    import jax
    import numpy as np
    import xarray
    from graphcast import checkpoint, data_utils, graphcast, icosahedral_mesh, normalization

    with open(a.checkpoint, 'rb') as f:
        ck = checkpoint.load(f, graphcast.CheckPoint)
    params, model_config, task_config = ck.params, ck.model_config, ck.task_config
    example = xarray.load_dataset(a.example).compute()
    mean = xarray.load_dataset(os.path.join(a.stats, 'mean_by_level.nc')).compute()
    std = xarray.load_dataset(os.path.join(a.stats, 'stddev_by_level.nc')).compute()
    windows = example.sizes['time'] - 2
    if a.pairs:
        windows = min(windows, a.pairs)

    def normalised(k):
        window = example.isel(time=slice(k, k + 3))
        inputs, _, forcings = data_utils.extract_inputs_targets_forcings(window, target_lead_times=slice('6h', '6h'), **dataclasses.asdict(task_config))
        return normalization.normalize(inputs, std, mean), normalization.normalize(forcings, std, mean)

    first = normalised(0)[0]  # the grid's latitudes and longitudes: what the model builds its edges from

    def features_of(inputs, forcings):
        def f():
            model = graphcast.GraphCast(model_config, task_config)
            model._maybe_init(first)
            return model._inputs_to_grid_node_features(inputs, forcings)

        return np.asarray(hk.without_apply_rng(hk.transform(f)).apply({}), dtype=np.float32)

    def both_ends(x):
        model = graphcast.GraphCast(model_config, task_config)
        model._maybe_init(first)
        before, _ = model._run_grid2mesh_gnn(x)
        return before, model._run_mesh_gnn(before)

    transformed = hk.without_apply_rng(hk.transform(both_ends))
    run = jax.jit(lambda x: transformed.apply(params, x))
    shapes = []

    def rows():
        for k in range(windows):
            before, after = (np.asarray(v)[:, 0, :a.width] for v in run(features_of(*normalised(k))))
            shapes.append(before.shape)
            print(f'pair {k}: {before.shape}, deviation {before.std():.4f} in, {after.std():.4f} out', flush=True)
            yield np.concatenate([before.ravel(), after.ravel()])

    os.makedirs(a.out, exist_ok=True)
    shape, digest = pairs.write_pairs(os.path.join(a.out, 'pairs.npy'), rows())
    places, width = shapes[0]
    vertices, edges = whole.write_mesh_places(icosahedral_mesh.get_hierarchy_of_triangular_meshes_for_sphere(splits=model_config.mesh_size), os.path.join(a.out, 'mesh_places.txt'))
    if vertices != places:
        sys.exit(f'{places} states for {vertices} mesh vertices')
    with open(os.path.join(a.out, 'elements.txt'), 'w', encoding='utf-8', newline='\n') as f:
        for side in ('input', 'output'):
            f.write(f'{side} places 0 {places} {width}\n')
    print(f'{shape[0]} pairs of {places} vertices x {width} values, {edges} directed mesh edges, {model_config.gnn_msg_steps} message-passing steps; sha256 {digest}')
    print('made from weights for non-commercial use: not to be passed on')


if __name__ == '__main__':
    main()
