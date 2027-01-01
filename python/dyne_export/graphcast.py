"""One step of the GraphCast network (JAX and Haiku) to ONNX, with fixed shapes (issue #561).

    python -m dyne_export.graphcast --code graphcast-checkout --checkpoint params.npz --example example.nc \
        --stats stats-dir --out exported/graphcast [--opset 18] [--name "GraphCast small"]
        [--revision TEXT] [--code-revision COMMIT] [--part all|processor] [--samples N] [--noise 0.1]

Download yourself: the code (github.com/google-deepmind/graphcast; written with tag v0.1.1, the layout the
checkpoint was published with) and, from the publisher's storage, the checkpoint (`params/GraphCast_small ...
.npz`), an example dataset of the same resolution and levels (`dataset/source-era5_..._res-1.0_levels-13_steps-01.nc`,
which gives a realistic input for the check) and the statistics `stats/mean_by_level.nc` and
`stats/stddev_by_level.nc`. **The weights are published for non-commercial use (CC BY-NC-SA 4.0 at the time
of writing): the exported file inherits that; do not pass on the weights or anything made from them.**

What is exported: the learned part of one 6-hour step, in 32-bit floating point,

    grid_node_features (grid points, 1, input channels)
      -> encoder from the grid to the mesh -> the message-passing steps on the mesh -> decoder to the grid ->
    grid_node_outputs (grid points, 1, output channels)

(the methods `_run_grid2mesh_gnn`, `_run_mesh_gnn`, `_run_mesh2grid_gnn` of the reference code). The mesh and its
edges are fixed at export and become constants; the mesh is also written as text to `mesh_places.txt` (vertex
positions on the unit sphere and the directed edges of the merged mesh). Outside the graph, to be done around it: packing the data into
the feature tensor, the normalisation of inputs, undoing it and adding the predicted difference to the last
state, and the loop over forecast steps (the repetition).

For the whole model `places.txt` holds the positions of all grid points and then of all mesh vertices: what Dyne's
conversion with inherited weights needs besides the graph (`--places-file`).

`--part processor` exports the message passing on the mesh alone (`_run_mesh_gnn`):

    mesh_nodes_in (mesh vertices, 1, latent values) -> mesh_nodes_out (mesh vertices, 1, latent values)

Its input is what the encoder gives for the example. `--samples N` then also writes N pairs at its two ends,
`sample_<k>_in.pb` and `sample_<k>_out.pb` (ONNX's serialised tensors), computed by JAX: pair 0 is the example
itself, the others are the example's normalised features with seeded Gaussian noise of standard deviation
`--noise` added before the encoder. They are made with the weights, so the weights' licence applies to them, and
they are variations of ONE weather state, not a sample of the model's real inputs.

Tool: `jax2onnx.to_onnx`. Written and run with Python 3.12, jax 0.12.1, dm-haiku 0.0.17, jax2onnx 0.23.0,
xarray 2024.11.0, pandas 2.2.3 (newer xarray failed in the reference code's data helpers). The export needs
about 14 GB of temporary disk under `--out` and about 8 GiB of memory.

Two things this script does beyond calling the tools:
1. jax2onnx writes a constant that is broadcast (a bias repeated for every edge) at its full size, which makes
   the raw export about 14 GB. Every initializer that does not vary along an axis, and is read only by
   element-wise operators that broadcast, is replaced by the same values with that axis of size 1. The check
   at the end compares shapes and values of the result.
2. The check runs ONNX Runtime with one thread (as `dyne_export.common.run_onnx` always does). With more threads
   ONNX Runtime 1.29.0 returned wrong results that changed from run to run on this graph, which sums the edges'
   messages into nodes with `ScatterND` (reduction "add") and repeated indices.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import dataclasses
import importlib.metadata
import os
import shutil
import sys

from . import common, parameters as learned, reference

#: The element-wise operators that broadcast their inputs.
BROADCASTING = {'Add', 'Sub', 'Mul', 'Div', 'Where', 'Greater', 'Less', 'Equal', 'Max', 'Min', 'Pow', 'And', 'Or'}


def shrink_broadcast_constants(proto, base_dir):
    """Replaces, in place, every initializer of 4096 elements or more that does not vary along an axis and is
    read only by broadcasting operators by its form with that axis of size 1. Returns how many were replaced.
    Afterwards every initializer holds its values as raw bytes in memory."""
    import numpy as np
    import onnx

    dtypes = {onnx.TensorProto.FLOAT: np.float32, onnx.TensorProto.INT64: np.int64, onnx.TensorProto.INT32: np.int32,
              onnx.TensorProto.BOOL: np.bool_, onnx.TensorProto.DOUBLE: np.float64}

    def read(t):
        if t.data_location != onnx.TensorProto.EXTERNAL:
            return onnx.numpy_helper.to_array(t)
        info = {kv.key: kv.value for kv in t.external_data}
        count = int(np.prod(t.dims)) if len(t.dims) else 1
        # mapped, not copied: the raw file is larger than memory
        return np.memmap(os.path.join(base_dir, info['location']), dtype=dtypes[t.data_type], mode='r',
                         offset=int(info.get('offset', 0)), shape=(count,)).reshape(tuple(t.dims))

    def shrink(arr):
        for axis in range(arr.ndim):
            if arr.shape[axis] > 1:
                first = np.take(arr, [0], axis=axis)
                if np.array_equal(np.broadcast_to(first, arr.shape), arr):
                    arr = first
        return np.ascontiguousarray(arr)

    consumers = {}
    for node in proto.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node.op_type)
    shrunk = 0
    for t in proto.graph.initializer:
        arr = read(t)
        new = arr
        if arr.size >= 4096 and consumers.get(t.name) and all(op in BROADCASTING for op in consumers[t.name]):
            new = shrink(arr)
            shrunk += int(new.size != arr.size)
        t.CopyFrom(onnx.numpy_helper.from_array(np.array(new), name=t.name))
    return shrunk


def write_mesh_places(meshes, path):
    """Writes the mesh as text, one line each: `place <number> <x> <y> <z>` for every vertex of the finest
    mesh (on the unit sphere, numbered as the model numbers them) and `edge <a> <b>` for every edge of the
    merged mesh of all levels, from sender to receiver, in the order the model's message passing uses. This is
    the form Dyne's declaration of places reads. Returns (vertices, edges). `meshes` is the reference code's
    list of meshes, coarsest first."""
    from graphcast import icosahedral_mesh

    merged = icosahedral_mesh.merge_meshes(meshes)
    senders, receivers = icosahedral_mesh.faces_to_edges(merged.faces)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for k, (x, y, z) in enumerate(merged.vertices.tolist()):
            f.write(f'place {k} {x!r} {y!r} {z!r}\n')
        for s, r in zip(senders.tolist(), receivers.tolist()):
            f.write(f'edge {s} {r}\n')
    return len(merged.vertices), len(senders)


def grid_positions(latitudes, longitudes):
    """The grid points on the unit sphere in the axes of the mesh, latitude by latitude as the model numbers them
    (degrees in, rows of x, y, z out)."""
    import numpy as np

    lat, lon = np.deg2rad(np.asarray(latitudes, dtype=np.float64)), np.deg2rad(np.asarray(longitudes, dtype=np.float64))
    lat, lon = (v.ravel() for v in np.meshgrid(lat, lon, indexing='ij'))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def write_all_places(grid, mesh, path):
    """Writes the positions of the grid points and then of the mesh vertices, one line `place <number> <x> <y> <z>`
    each: the places of the whole model, set after set as its graph names them. No edges: they are in the graph."""
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for k, (x, y, z) in enumerate([*grid.tolist(), *mesh.tolist()]):
            f.write(f'place {k} {x!r} {y!r} {z!r}\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--code', required=True, help='checkout of the reference code (tag v0.1.1)')
    p.add_argument('--checkpoint', required=True, help='the params .npz')
    p.add_argument('--example', required=True, help='an example dataset .nc of the same resolution and levels')
    p.add_argument('--stats', required=True, help='directory with mean_by_level.nc and stddev_by_level.nc')
    p.add_argument('--out', required=True)
    p.add_argument('--opset', type=int, default=18)
    p.add_argument('--part', choices=('all', 'processor'), default='all', help='the whole step, or the message passing on the mesh alone')
    p.add_argument('--samples', type=int, default=0, help="with --part processor: how many pairs at the processor's ends to write")
    p.add_argument('--noise', type=float, default=0.1, help='with --samples: the noise on the normalised features')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--name', default='GraphCast')
    p.add_argument('--revision', default='not given', help="the checkpoint's identification, for the record")
    p.add_argument('--code-revision', default='not given', help="the code's commit, for the record")
    a = p.parse_args()
    sys.path.insert(0, a.code)  # only the model's definition is imported from the checkout

    import haiku as hk
    import jax
    import jax2onnx
    import numpy as np
    import onnx
    import xarray
    from graphcast import checkpoint, data_utils, graphcast, icosahedral_mesh, normalization

    # the checkpoint, and a real input: the example data, normalised as the model expects
    with open(a.checkpoint, 'rb') as f:
        ck = checkpoint.load(f, graphcast.CheckPoint)
    params, model_config, task_config = ck.params, ck.model_config, ck.task_config
    example = xarray.load_dataset(a.example).compute()
    inputs, _, forcings = data_utils.extract_inputs_targets_forcings(example, target_lead_times=slice('6h', '6h'), **dataclasses.asdict(task_config))
    mean = xarray.load_dataset(os.path.join(a.stats, 'mean_by_level.nc')).compute()
    std = xarray.load_dataset(os.path.join(a.stats, 'stddev_by_level.nc')).compute()
    norm_inputs = normalization.normalize(inputs, std, mean)
    norm_forcings = normalization.normalize(forcings, std, mean)

    def features_fn():
        """The data as the feature tensor (grid points, batch, channels); this stays outside the graph."""
        model = graphcast.GraphCast(model_config, task_config)
        model._maybe_init(norm_inputs)
        return model._inputs_to_grid_node_features(norm_inputs, norm_forcings)

    def core_fn(grid_node_features):
        """The three graph networks of one step: what is exported."""
        model = graphcast.GraphCast(model_config, task_config)
        model._maybe_init(norm_inputs)  # builds the mesh and the edges from the grid's latitudes and longitudes
        mesh_nodes, grid_nodes = model._run_grid2mesh_gnn(grid_node_features)
        mesh_nodes = model._run_mesh_gnn(mesh_nodes)
        return model._run_mesh2grid_gnn(mesh_nodes, grid_nodes)

    def built():
        model = graphcast.GraphCast(model_config, task_config)
        model._maybe_init(norm_inputs)
        return model

    # step 1: the fixed input shape is the example's; step 2: one step, the loop over steps stays outside
    features = np.asarray(hk.without_apply_rng(hk.transform(features_fn)).apply({}), dtype=np.float32)
    names = ('grid_node_features', 'grid_node_outputs')
    core = hk.without_apply_rng(hk.transform(core_fn))
    if a.part == 'processor':
        names = ('mesh_nodes_in', 'mesh_nodes_out')
        encoder = hk.without_apply_rng(hk.transform(lambda x: built()._run_grid2mesh_gnn(x)[0]))
        encode = jax.jit(lambda x: encoder.apply(params, x))
        core = hk.without_apply_rng(hk.transform(lambda x: built()._run_mesh_gnn(x)))
        grid_features = features
        features = np.asarray(encode(grid_features), dtype=np.float32)

    def one_step(x):
        return core.apply(params, x)

    run = jax.jit(one_step)
    expected = np.asarray(run(features))
    os.makedirs(a.out, exist_ok=True)
    if a.part == 'processor':
        rng = np.random.default_rng(a.seed)
        for k in range(a.samples):
            noise = 0 if k == 0 else a.noise * rng.standard_normal(grid_features.shape)
            x = np.asarray(encode((grid_features + noise).astype(np.float32)), dtype=np.float32)
            reference.save_tensor(os.path.join(a.out, f'sample_{k}_in.pb'), x, names[0])
            reference.save_tensor(os.path.join(a.out, f'sample_{k}_out.pb'), np.asarray(run(x)), names[1])

    raw_dir = os.path.join(a.out, 'raw_tmp')
    os.makedirs(raw_dir, exist_ok=True)
    raw_path = os.path.join(raw_dir, 'model.onnx')
    jax2onnx.to_onnx(one_step, [jax.ShapeDtypeStruct(features.shape, features.dtype)], model_name='graphcast', opset=a.opset,
                     return_mode='file', output_path=raw_path, input_names=[names[0]], output_names=[names[1]])
    proto = onnx.load(raw_path, load_external_data=False)
    flat = not proto.functions and all(x.type not in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for n in proto.graph.node for x in n.attribute)
    if not flat:
        sys.exit('the exported graph has subgraphs or local functions; the shrinking of constants expects a flat graph')
    shrunk = shrink_broadcast_constants(proto, raw_dir)
    # step 3: the weights to a separate file (the checkpoint is 32-bit; a 16-bit tensor would be widened)
    common.widen_float16(proto)
    common.save_with_external_weights(proto, a.out)
    del proto
    names = learned.write(a.out, ((f'{module}/{name}', np.asarray(v)) for module, of in params.items() for name, v in of.items()))
    shutil.rmtree(raw_dir)
    # the mesh the message passing runs on, as places and edges (no weights in it)
    vertices, edges = write_mesh_places(icosahedral_mesh.get_hierarchy_of_triangular_meshes_for_sphere(splits=model_config.mesh_size), os.path.join(a.out, 'mesh_places.txt'))
    if a.part == 'all':
        mesh = icosahedral_mesh.get_hierarchy_of_triangular_meshes_for_sphere(splits=model_config.mesh_size)[-1].vertices
        write_all_places(grid_positions(example.lat.values, example.lon.values), mesh, os.path.join(a.out, 'places.txt'))
    # step 4: the check against JAX and the record
    parameters = int(sum(v.size for m in params.values() for v in m.values()))
    record = common.check_and_record(
        a.out, a.name, 'checkpoint and code as downloaded', f'checkpoint {a.revision}, code {a.code_revision}', [expected], {names[0]: features},
        f'JAX {jax.__version__} in 32 bits',
        [f"jax2onnx {importlib.metadata.version('jax2onnx')}, jax {jax.__version__}, dm-haiku {hk.__version__}, opset {a.opset}",
         f'part: {a.part}' + (f', {a.samples} sample pairs, noise {a.noise}, seed {a.seed}' if a.part == 'processor' else ''),
         f'{shrunk} constants reduced to the form that broadcasts', f'mesh_places.txt: {vertices} mesh vertices and {edges} directed mesh edges', f'{parameters} learned parameters',
         'the weights are for non-commercial use: this file is not to be passed on'], parameters=names)
    sys.exit(common.report(record))


if __name__ == '__main__':
    main()
