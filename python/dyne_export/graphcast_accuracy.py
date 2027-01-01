"""How good are GraphCast's forecasts when Dyne has divided the model and sends less? (issue #561)

    python -m dyne_export.graphcast_accuracy inputs   COMMON --first 2016-01-05T00 --every 3846 --count 16
    dyne run out/ --inputs WORK/inputs --outputs WORK/outputs/NAME              # one directory per kind of exchange
    python -m dyne_export.graphcast_accuracy score    COMMON --row NAME ...
    python -m dyne_export.graphcast_accuracy tables   COMMON --row NAME ...
    python -m dyne_export.graphcast_accuracy forecast COMMON --first 2020-01-15T00 --every 2928 --count 3 --steps 40 \\
        --row original --row NAME=out/ [--dyne target/release/dyne]
    python -m dyne_export.graphcast_accuracy leads    COMMON --row original --row NAME ...

    COMMON: --code graphcast-checkout --checkpoint params.npz --stats stats-dir --work WORK [--plan out/plan.json --places places.txt]

The pages `docs/2026-12-29-graphcast-exchange-and-accuracy.md` and `docs/2026-12-29-graphcast-ten-days.md` were made with this.

**Needed, and not part of this repository:** GraphCast's published code (github.com/google-deepmind/graphcast, written with
tag v0.1.1; this script calls its data preparation, its network, the weights of its loss and its sun's radiation), the checkpoint of
1 degree and 13 levels, and the statistics `mean_by_level.nc`, `stddev_by_level.nc` and `diffs_stddev_by_level.nc`: see
`dyne_export.graphcast`, which exports the same checkpoint for Dyne. The weights are for non-commercial use. The states of the weather (ERA5
at 1 degree, every 6 hours) and the usual weather of a day (ERA5's mean of 1990 to 2019 at 1.5 degrees, brought to 1 degree by linear
interpolation) are read from the public WeatherBench 2 storage and kept in WORK, about 25 MB for each time. Nothing of all this is to be put into
the repository.

`inputs` writes the input of every forecast for `dyne run`, and computes the original model's output with all values in 64 bits (JAX,
one device), for the start and for 6 hours earlier. `score` compares the outputs of one step with the original's and with ERA5. `forecast`
feeds the output back: a state of the forecast and the one before it are the input of the next step, precipitation included, in 32 bits; the
sun's radiation and the time of day and year are computed for every step's own time, as the published code does. It can be stopped and goes on
where it was. `--plan` and `--places` (what the conversion was given) add the errors by distance from the nearest cut between two devices.

An error is a root mean square with the area weights of GraphCast's loss, in units of the published standard deviation of a 6-hour
change of the variable at the level; the levels of a variable count equally.

Needs numpy, jax, dm-haiku, xarray, pandas, onnx, numcodecs (tried: Python 3.12, jax 0.12.1, dm-haiku 0.0.17, xarray 2024.11.0, pandas 2.2.3).

Written by an AI assistant (Claude Code), 2026-12-29.
"""

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np

STORE = 'https://storage.googleapis.com/weatherbench2/datasets/'
STATES = STORE + 'era5/1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr'
USUAL = STORE + 'era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr'
SURFACE = ['10m_u_component_of_wind', '10m_v_component_of_wind', '2m_temperature', 'mean_sea_level_pressure', 'total_precipitation_6hr']
LEVELLED = ['geopotential', 'specific_humidity', 'temperature', 'u_component_of_wind', 'v_component_of_wind', 'vertical_velocity']
FIXED = ['geopotential_at_surface', 'land_sea_mask']
KINDS = sorted(SURFACE + LEVELLED)
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
#: The outputs of a grid point in the model's order: the variables by name, the levels of each from the top.
COLUMNS = [(v, k) for v in KINDS for k in (range(len(LEVELS)) if v in LEVELLED else [None])]
OF_KIND = [[c for c, (w, _) in enumerate(COLUMNS) if w == v] for v in KINDS]
SHORT = ['wind u 10 m', 'wind v 10 m', 'temp. 2 m', 'geopot.', 'pressure', 'humidity', 'temp.', 'precip.', 'wind u', 'wind v', 'vert. vel.']
BASELINES = ['constant', 'last output', 'start']
STEP = np.timedelta64(6, 'h')
#: Steps from the nearest cut, on the finest mesh: everything, then the bands.
BANDS = [('all', 0, 10**9), ('within 1 step', 0, 1), ('2 to 4', 2, 4), ('5 and more', 5, 10**9)]
#: Columns shown in physical units: name, variable, level, unit, factor.
UNITS = [('geopot. 500', 'geopotential', 500, 'm2/s2', 1), ('temp. 850', 'temperature', 850, 'K', 1), ('humidity 700', 'specific_humidity', 700, 'g/kg', 1e3),
         ('wind u 850', 'u_component_of_wind', 850, 'm/s', 1), ('wind v 850', 'v_component_of_wind', 850, 'm/s', 1), ('vert. vel. 500', 'vertical_velocity', 500, 'Pa/s', 1),
         ('temp. 2 m', '2m_temperature', None, 'K', 1), ('pressure', 'mean_sea_level_pressure', None, 'Pa', 1), ('wind u 10 m', '10m_u_component_of_wind', None, 'm/s', 1),
         ('wind v 10 m', '10m_v_component_of_wind', None, 'm/s', 1), ('precip.', 'total_precipitation_6hr', None, 'mm', 1e3)]


def starts(first, every_hours, count):
    """The times at which the forecasts start."""
    return [np.datetime64(first, 'h') + k * np.timedelta64(every_hours, 'h') for k in range(count)]


def to_grid(values, lat, lon):
    """`values` (..., lat, lon) on an even grid with both poles, latitudes rising, brought to 1 degree: linear, around the globe."""
    def between(at, points, ring):
        step = points[1] - points[0]
        x = (at - points[0]) / step
        k = np.floor(x + 1e-9).astype(int)
        part = np.clip(x - k, 0, 1)
        last = len(points)
        return (k % last, (k + 1) % last, part) if ring else (np.minimum(k, last - 1), np.minimum(k + 1, last - 1), part)
    a, b, p = between(np.arange(-90, 91.0), lat, False)
    values = values[..., a, :] * (1 - p[:, None]) + values[..., b, :] * p[:, None]
    a, b, p = between(np.arange(360.0), lon, True)
    return values[..., a] * (1 - p) + values[..., b] * p


def steps_from_cut(part, edges):
    """For every vertex the steps over `edges` (pairs, both ways) to the nearest vertex of another part: 1 beside a cut."""
    edges = np.asarray(edges)
    far = np.iinfo(np.int64).max
    steps = np.full(len(part), far)
    steps[edges[part[edges[:, 0]] != part[edges[:, 1]], 0]] = 1
    k = 1
    while True:
        new = edges[(steps[edges[:, 0]] == k) & (steps[edges[:, 1]] == far), 1]
        if not len(new):
            return steps
        k += 1
        steps[new] = k


def kinds_of(squares):
    """(..., columns) mean squares to (..., kinds) roots; the levels of a kind count equally."""
    return np.stack([np.sqrt(squares[..., c].mean(-1)) for c in OF_KIND], -1)


class Weather:
    """States of the weather as tables: a row per grid point (latitudes from the south, then longitudes), a column per output."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.meta = {}

    def chunk(self, store, variable, key):
        import numcodecs

        if store not in self.meta:
            self.meta[store] = json.loads(self.get(store + '/.zmetadata'))['metadata']
        m = self.meta[store][variable + '/.zarray']
        raw = numcodecs.get_codec(m['compressor']).decode(self.get(f'{store}/{variable}/{key}'))
        return np.frombuffer(raw, m['dtype']).reshape(m['chunks'], order=m['order'])

    @staticmethod
    def get(url):
        for wait in (1, 2, 4, 8, None):
            try:
                return urllib.request.urlopen(url, timeout=120).read()
            except OSError:
                if wait is None:
                    raise
                time.sleep(wait)

    def kept(self, name, make):
        path = os.path.join(self.folder, name + '.npy')
        if not os.path.exists(path):
            a = np.ascontiguousarray(make())
            if not np.isfinite(a).all():
                raise SystemExit(f'{name}: a value is not finite')
            np.save(path + '.part.npy', a)
            os.replace(path + '.part.npy', path)
        return np.load(path)

    @staticmethod
    def northwards(a, lat):
        a = np.swapaxes(a, -1, -2)
        return a[..., ::-1, :] if lat[0] > lat[-1] else a

    def fixed(self):
        """The height of the ground and the share of land, (2, 181, 360)."""
        return self.kept('fixed', lambda: np.stack([self.northwards(self.chunk(STATES, v, '0.0'), self.chunk(STATES, 'latitude', '0')) for v in FIXED]))

    def state(self, when):
        def make():
            k = int((when - np.datetime64('1959-01-01T00')) / STEP)
            lat, hours = self.chunk(STATES, 'latitude', '0'), self.meta_times(k)
            if hours != 6 * k:
                raise SystemExit(f'{when}: the storage has another time there')
            read = {v: self.northwards(self.chunk(STATES, v, f'{k // 4}.0.0' + ('.0' if v in LEVELLED else ''))[k % 4], lat) for v in KINDS}
            return np.stack([(read[v] if l is None else read[v][l]).reshape(-1) for v, l in COLUMNS], -1).astype(np.float32)
        return self.kept('state-' + str(when.astype('datetime64[h]')), make)

    def meta_times(self, k):
        c = self.chunk(STATES, 'time', '0').shape[0]
        return self.chunk(STATES, 'time', str(k // c))[k % c]

    def usual(self, when):
        """The mean of 1990 to 2019 at this day of the year and hour."""
        day = int((when.astype('datetime64[D]') - when.astype('datetime64[Y]').astype('datetime64[D]')).astype(int))
        hour = int((when - when.astype('datetime64[D]')) / STEP)

        def make():
            lat, lon = self.chunk(USUAL, 'latitude', '0'), self.chunk(USUAL, 'longitude', '0')
            read = {}

            def field(v, l):
                key = f'0.{day // 30}' + ('' if l is None else f'.{l // 3}') + '.0.0'
                if (v, key) not in read:
                    read[v, key] = self.northwards(self.chunk(USUAL, v, key), lat)[hour, day % 30]
                return read[v, key] if l is None else read[v, key][l % 3]
            return np.stack([to_grid(field(v, l).astype(np.float64), np.sort(lat), lon).reshape(-1) for v, l in COLUMNS], -1).astype(np.float32)
        return self.kept(f'usual-{day:03d}-{6 * hour:02d}', make)


class Model:
    """The published model around its network, by the published code."""

    def __init__(self, args, weather):
        os.environ['JAX_ENABLE_X64'] = '1'
        sys.path.insert(0, args.code)
        import haiku as hk
        import jax
        import jax.numpy as jnp
        import xarray
        from graphcast import checkpoint, data_utils, graphcast, losses, normalization

        with open(args.checkpoint, 'rb') as f:
            ck = checkpoint.load(f, graphcast.CheckPoint)
        if list(ck.task_config.pressure_levels) != LEVELS or sorted(ck.task_config.target_variables) != KINDS:
            raise SystemExit('the checkpoint is not the one of 1 degree and 13 levels')
        stat = {n: xarray.load_dataset(os.path.join(args.stats, n + '_by_level.nc')).compute() for n in ('mean', 'stddev', 'diffs_stddev')}
        column = lambda d: np.array([float(d[v]) if l is None else float(d[v].sel(level=LEVELS[l])) for v, l in COLUMNS])
        self.mean, self.change = column(stat['mean']), column(stat['diffs_stddev'])
        lat = xarray.DataArray(np.zeros(181), dims='lat', coords={'lat': np.arange(-90, 91.0)})
        w = np.repeat(np.asarray(losses.normalized_latitude_weights(lat)), 360)
        self.area = w / w.sum()
        self.weather, self.xarray, self.jnp, self.compiled = weather, xarray, jnp, None
        self.weights = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), ck.params)

        def network(shape, call):
            def go(*x):
                m = graphcast.GraphCast(ck.model_config, ck.task_config)
                m._maybe_init(shape)
                return call(m, *x)
            return hk.without_apply_rng(hk.transform(go)).apply

        def features(ds):
            i, _, f = data_utils.extract_inputs_targets_forcings(ds, target_lead_times=slice('6h', '6h'), **dataclasses.asdict(ck.task_config))
            i, f = (normalization.normalize(x, stat['stddev'], stat['mean']) for x in (i, f))
            self.shape = i
            return np.asarray(network(i, lambda m: m._inputs_to_grid_node_features(i, f))({}), np.float32)

        def whole(m, x):
            mesh, grid = m._run_grid2mesh_gnn(x)
            return m._run_mesh2grid_gnn(m._run_mesh_gnn(mesh), grid)
        self._features = features
        self._network = lambda: jax.jit(network(self.shape, whole))

    def features(self, before, now, when):
        """The network's input for a step from `now`, the state at the time `when`; `before`: the state 6 hours earlier."""
        def layers(v):
            c = OF_KIND[KINDS.index(v)]
            # (the third time is the target's: its state is not read, only its time)
            a = np.stack([s[:, c].T.reshape(-1, 181, 360) for s in (before, now, now)])[None]
            return (('batch', 'time', 'level', 'lat', 'lon'), a) if v in LEVELLED else (('batch', 'time', 'lat', 'lon'), a[:, :, 0])
        data = {v: (('lat', 'lon'), a) for v, a in zip(FIXED, self.weather.fixed().astype(np.float32))}
        data.update({v: layers(v) for v in KINDS})
        t = np.array([when - STEP, when, when + STEP], 'datetime64[ns]')
        return self._features(self.xarray.Dataset(data, coords=dict(
            lat=np.arange(-90, 91, dtype=np.float32), lon=np.arange(360, dtype=np.float32), level=np.array(LEVELS, np.int32), time=t - t[0], datetime=(('batch', 'time'), t[None]))))

    def run(self, x):
        """The original network with all values in 64 bits. Call [`features`] first."""
        if self.compiled is None:
            self.compiled = self._network()
        return np.asarray(self.compiled(self.weights, self.jnp.asarray(np.asarray(x, np.float64))))

    def after(self, output, now):
        """The state that an output of the network means, for a step from `now`."""
        return np.asarray(output, np.float64).reshape(-1, len(COLUMNS)) * self.change + now


class Scores:
    """Mean squares per band of the distance from a cut and per column, in units of a 6-hour change."""

    def __init__(self, args, model):
        self.change, self.area = model.change, model.area
        masks = [np.ones(len(model.area), bool)]
        if args.plan:
            steps = cut_steps(args)
            masks += [(steps >= a) & (steps <= b) for _, a, b in BANDS[1:]]
        self.weights = np.stack([np.where(m, model.area, 0) / model.area[m].sum() for m in masks])

    def of(self, a, b):
        return self.weights @ ((a - b) / self.change) ** 2


def cut_steps(args):
    """The steps from the nearest cut of the mesh vertex every grid point is with."""
    from graphcast import icosahedral_mesh

    with open(args.plan, encoding='utf-8') as f:
        plan = json.load(f)
    with open(args.places, encoding='utf-8') as f:
        pos = np.array([[float(x) for x in line.split()[2:5]] for line in f if line.startswith('place')])
    part = np.full(len(pos), -1)
    for p in plan['parts']:
        for a, b in p['units']:
            part[a:b + 1] = p['id']
    grid, mesh = pos[:181 * 360], pos[181 * 360:]
    level = int(round(np.log2((len(mesh) - 2) / 10) / 2))
    finest = icosahedral_mesh.get_hierarchy_of_triangular_meshes_for_sphere(splits=level)[-1]
    if np.abs(np.asarray(finest.vertices) - mesh).max() > 1e-5:
        raise SystemExit('the places are not those of the mesh')
    near = np.concatenate([np.argmax(g @ mesh.T, 1) for g in np.array_split(grid, 64)])
    f = np.asarray(finest.faces)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return steps_from_cut(part[len(grid):], np.concatenate([e, e[:, ::-1]]))[near]


def write_input(folder, x):
    import onnx

    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, 'input_0.pb'), 'wb') as f:
        f.write(onnx.numpy_helper.from_array(np.ascontiguousarray(x), 'grid_node_features').SerializeToString())


def read_output(folder):
    import onnx

    return onnx.numpy_helper.to_array(onnx.load_tensor(os.path.join(folder, 'output_0.pb')))


def of_start(args, *more):
    return os.path.join(args.work, *more)


def make_inputs(args, weather, model):
    for name in ('inputs', 'originals'):
        os.makedirs(of_start(args, name), exist_ok=True)
    times = starts(args.first, args.every, args.count)
    with open(of_start(args, 'starts.json'), 'w', encoding='utf-8') as f:
        json.dump([str(t) for t in times], f)
    for k, t in enumerate(times):
        for name, at in (('now', t), ('before', t - STEP)):
            path = of_start(args, 'originals', f'{k:02d}-{name}.npy')
            if os.path.exists(path):
                continue
            x = model.features(weather.state(at - STEP), weather.state(at), at)
            if name == 'now':
                write_input(of_start(args, 'inputs', f'{k:02d}'), x)
            np.save(path, model.run(x))
            print(t, name, flush=True)


def score(args, weather, model):
    scores = Scores(args, model)
    os.makedirs(of_start(args, 'scores'), exist_ok=True)
    with open(of_start(args, 'starts.json'), encoding='utf-8') as f:
        times = [np.datetime64(t, 'h') for t in json.load(f)]
    for row in args.row:
        out, worst, points = [], 0.0, 0.0
        for k, t in enumerate(times):
            now, truth = weather.state(t), weather.state(t + STEP).astype(np.float64)
            y = np.load(of_start(args, 'originals', f'{k:02d}-now.npy'))
            original = model.after(y, now)
            if row == 'original':
                got = original
            elif row == 'constant':
                got = np.broadcast_to(model.mean, truth.shape)
            elif row == 'start':
                got = now.astype(np.float64)
            elif row == 'last output':
                got = model.after(np.load(of_start(args, 'originals', f'{k:02d}-before.npy')), weather.state(t - STEP))
            else:
                g = read_output(of_start(args, 'outputs', row, f'{k:02d}')).astype(np.float64)
                worst = max(worst, float((np.abs(g - y) / (1 + np.abs(y))).max()))
                got = model.after(g, now)
            if not np.isfinite(got).all():
                raise SystemExit(f'{row}, {t}: a value is not finite')
            out.append([scores.of(got, original), scores.of(got, truth)])
            points = points + (kinds_of(((got - truth) / model.change)[:, None] ** 2)[:, 0] ** 2).mean(-1) / len(times)
        np.savez(of_start(args, 'scores', row + '.npz'), squares=np.array(out), worst=worst, points=points)
        print(f'{row}: largest |got - expected| / (1 + |expected|) {worst:.2g}', flush=True)


def line(label, numbers, form='%.3f'):
    return f'| {label} | ' + ' | '.join(form % x for x in numbers) + ' |'


def heading(first, names):
    return f'| {first} | ' + ' | '.join(names) + ' |\n|---|' + '---:|' * len(names)


def tables(args, weather, model):
    rows = ['original'] + args.row
    s = {r: np.load(of_start(args, 'scores', r + '.npz'))['squares'] for r in rows + BASELINES}
    mean = {r: a.mean(0) for r, a in s.items()}  # (against, band, column)
    for against, title in ((1, 'error against ERA5'), (0, "difference from the original")):
        print(f'\n## {title}\n\n' + heading('row', SHORT))
        for r in rows + BASELINES:
            print(line(r, kinds_of(mean[r][against, 0])))
        chosen = [COLUMNS.index((v, None if l is None else LEVELS.index(l))) for _, v, l, _, _ in UNITS]
        print('\n' + heading('row', [f'{n} ({u})' for n, _, _, u, _ in UNITS]))
        for r in rows + BASELINES:
            print(line(r, (np.sqrt(mean[r][against, 0]) * model.change)[chosen] * [f for *_, f in UNITS], '%.3g'))
    for b in range(mean['original'].shape[1]):
        truth = {r: kinds_of(mean[r][1, b]) for r in s}
        best = np.min([truth[r] for r in BASELINES], 0)
        print(f'\n## error against ERA5 as a ratio to the original, {BANDS[b][0]}\n\n' + heading('row', SHORT + ['all together', 'loses to a baseline']))
        for r in args.row:
            ratio = truth[r] / truth['original']
            lost = ', '.join(n for n, a, c in zip(SHORT, truth[r], best) if a >= c) or 'no'
            print(line(r, ratio)[:-1] + '| %.3f | %s |' % (np.sqrt((truth[r] ** 2).mean() / (truth['original'] ** 2).mean()), lost))


def forecast(args, weather, model):
    """Every row's forecast from every start, scored at every step against the original's forecast and against ERA5."""
    scores = Scores(args, model)
    times = starts(args.first, args.every, args.count)
    kept = lambda k, step: of_start(args, 'ten-days', 'original', f'{k:02d}-{step:03d}.npy')
    os.makedirs(os.path.dirname(kept(0, 0)), exist_ok=True)
    for given in args.row:
        row, _, directory = given.partition('=')
        folder = of_start(args, 'ten-days', row)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, 'progress.npz')
        done = np.load(path) if os.path.exists(path) else None
        states = done['states'] if done is not None else np.stack([[weather.state(t - STEP), weather.state(t)] for t in times])
        out = list(done['squares']) if done is not None else []
        if done is not None and list(done['times']) != [str(t) for t in times]:
            raise SystemExit(f'{path} is of other starts')
        for step in range(len(out), args.steps):
            began = time.time()
            at = [t + step * STEP for t in times]
            xs = [model.features(s[0], s[1], t) for s, t in zip(states, at)]
            if row == 'original':
                ys = [model.run(x) for x in xs]
            elif directory:
                for k, x in enumerate(xs):
                    write_input(os.path.join(folder, 'in', f'{k:02d}'), x)
                subprocess.run([args.dyne, 'run', directory, '--inputs', os.path.join(folder, 'in'), '--outputs', os.path.join(folder, 'out')], check=True, stdout=subprocess.DEVNULL)
                ys = [read_output(os.path.join(folder, 'out', f'{k:02d}')) for k in range(len(xs))]
            else:
                raise SystemExit(f'--row {row}: say which converted model, NAME=DIRECTORY')
            new = np.stack([model.after(y, s[1]) for y, s in zip(ys, states)]).astype(np.float32)
            if not np.isfinite(new).all():
                raise SystemExit(f'{row}: a value is not finite after step {step + 1}')
            states = np.stack([states[:, 1], new], 1)
            squares = []
            for k, t in enumerate(at):
                if row == 'original':
                    np.save(kept(k, step + 1), new[k])
                squares.append([scores.of(new[k].astype(np.float64), np.load(kept(k, step + 1))), scores.of(new[k].astype(np.float64), weather.state(t + STEP))])
            out.append(np.array(squares))
            np.savez(path + '.part.npz', states=states, squares=np.array(out), times=np.array([str(t) for t in times]))
            os.replace(path + '.part.npz', path)
            print(f'{row}, step {step + 1}: {time.time() - began:.0f} s', flush=True)
    # what a forecast is compared with, at every lead time
    for name in ('start', 'constant', 'usual'):
        path = of_start(args, 'ten-days', name + '.npz')
        if os.path.exists(path):
            continue
        rows = []
        for step in range(1, args.steps + 1):
            at = [t + step * STEP for t in times]
            got = [weather.state(t) if name == 'start' else model.mean if name == 'constant' else weather.usual(a) for t, a in zip(times, at)]
            truth = [scores.of(g, weather.state(a).astype(np.float64)) for g, a in zip(got, at)]
            rows.append([[np.zeros_like(x), x] for x in truth])
        np.savez(path, squares=np.array(rows))


def leads(args, weather, model):
    base = ['start', 'constant', 'usual']
    read = lambda r: np.load(of_start(args, 'ten-days', r + '.npz' if r in base else os.path.join(r, 'progress.npz')))['squares']
    s = {r: read(r) for r in args.row + base}  # (step, start, against, band, column)
    steps = min(len(a) for a in s.values())
    shown = [n for n in (1, 4, 8, 12, 20, 28, 40) if n <= steps]
    days = lambda n: f'{n / 4:g} d'
    mean = {r: a[:steps].mean(1) for r, a in s.items()}
    truth = {r: kinds_of(m[:, 1]) for r, m in mean.items()}  # (step, band, kind)
    others = [r for r in args.row if r != 'original']
    for c, n in enumerate(SHORT):
        print(f'\n## {n}: error against ERA5\n\n' + heading('row', [days(k) for k in shown]))
        for r in args.row + base:
            print(line(r, [truth[r][k - 1, 0, c] for k in shown]))
    for b in range(mean['original'].shape[2]):
        for r in others:
            print(f'\n## {r}: error against ERA5 as a ratio to the original, {BANDS[b][0]}\n\n' + heading('lead time', SHORT + ['all together']))
            for k in shown:
                a, o = truth[r][k - 1, b], truth['original'][k - 1, b]
                print(line(days(k), list(a / o) + [np.sqrt((a ** 2).mean() / (o ** 2).mean())]))
    print('\n## difference from the original forecast, as a share of the original\'s own error against ERA5\n\n' + heading('row', [days(k) for k in shown]))
    for r in others:
        d = kinds_of(mean[r][:, 0])[:, 0]
        print(line(r, [np.sqrt((d[k - 1] ** 2).mean() / (truth['original'][k - 1, 0] ** 2).mean()) for k in shown]))
    print('\n## the first lead time at which a baseline is as good or better\n\n' + heading('row', SHORT))
    for r in args.row:
        first = []
        for c in range(len(KINDS)):
            lost = np.flatnonzero(truth[r][:, 0, c] >= np.min([truth[x][:, 0, c] for x in base], 0))
            first.append(days(lost[0] + 1) if len(lost) else 'never')
        print(f'| {r} | ' + ' | '.join(first) + ' |')
    print('\n## all kinds together, ratio to the original for every start\n\n' + heading('row, start', [days(k) for k in shown]))
    for r in others:
        for k in range(s[r].shape[1]):
            a, o = (kinds_of(s[x][:steps, k, 1, 0]) for x in (r, 'original'))
            print(line(f'{r}, {k + 1}', [np.sqrt((a[n - 1] ** 2).mean() / (o[n - 1] ** 2).mean()) for n in shown]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('command', choices=['inputs', 'score', 'tables', 'forecast', 'leads'])
    for name in ('code', 'checkpoint', 'stats', 'work'):
        ap.add_argument('--' + name, required=True)
    ap.add_argument('--first', default='2016-01-05T00', help='the first start')
    ap.add_argument('--every', type=int, default=160 * 24 + 6, help='hours between two starts')
    ap.add_argument('--count', type=int, default=16)
    ap.add_argument('--steps', type=int, default=40)
    ap.add_argument('--row', action='append', default=[], help='a name; for forecast NAME=DIRECTORY of the converted model')
    ap.add_argument('--dyne', default='dyne')
    ap.add_argument('--plan', help='plan.json of the conversion, for the distance from the cuts (with --places)')
    ap.add_argument('--places')
    args = ap.parse_args(argv)
    if bool(args.plan) != bool(args.places):
        ap.error('--plan and --places go together')
    weather = Weather(os.path.join(args.work, 'weather'))
    model = Model(args, weather)
    {'inputs': make_inputs, 'score': score, 'tables': tables, 'forecast': forecast, 'leads': leads}[args.command](args, weather, model)


if __name__ == '__main__':
    main()
