"""Run the parts of the descriptive study.

    python -m rqadesc.run <repo_root> <out_dir> P1|P2|P3|P4|P5|S

Each dataset writes <name>.npy (windows × dissimilarities × rules × levels × metrics, float32) and
<name>.pkl (meta frame, calibration). Existing datasets are skipped, so a run can be resumed."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from geobench import sim
from . import data, geometry as g, surrogates

CHUNK, PROCS = 100, 4


def _work(args):
    s, eps, diss, ks = args
    return g.compute(s, eps, diss, ks)


def build_states(xs, meta, scale, m, w):
    return np.concatenate([g.states(xs[p] / scale, grp.end.to_numpy(), m=m, w=w)
                           for p, grp in meta.groupby('path', sort=False)]) if meta.path.is_monotonic_increasing \
        else np.stack([g.states(xs[p] / scale, [t], m=m, w=w)[0] for p, t in zip(meta.path, meta.end)])


def run_dataset(name, xs, meta, out, calib=None, diss=None, ks=g.KS, m=g.M, w=g.W, calib_n=600):
    """Compute every setting for every window of one dataset. `calib` = (scale, eps) to reuse a calibration."""
    out = Path(out)
    if (out / f'{name}.pkl').exists():
        return pickle.load(open(out / f'{name}.pkl', 'rb'))['calib']
    diss = list(range(len(g.DISS))) if diss is None else list(diss)
    meta = meta.reset_index(drop=True)
    t0 = time.time()
    if calib is None:
        scale = np.nanmedian(np.concatenate(xs))                  # real series carry NaN on excluded days
    else:
        scale = calib[0]
    s_all = build_states(xs, meta, scale, m, w)
    if not (np.isfinite(scale) and np.isfinite(s_all).all() and (s_all > 0).all()):
        raise ValueError(f'{name}: states must be finite and positive (scale {scale})')
    if calib is None:
        pick = np.random.default_rng(0).choice(len(s_all), min(calib_n, len(s_all)), replace=False)
        eps = g.calibrate(s_all[pick], diss, ks)
        if not np.isfinite(eps).all():
            raise ValueError(f'{name}: calibration failed')
    else:
        eps = calib[1]
    shape = (len(s_all), len(diss), len(g.RULES), len(ks), len(g.METRICS))
    res = np.lib.format.open_memmap(out / f'{name}.npy', mode='w+', dtype=np.float32, shape=shape)
    jobs = [(s_all[i:i + CHUNK], eps, diss, ks) for i in range(0, len(s_all), CHUNK)]
    with Pool(PROCS) as pool:
        for j, r in enumerate(pool.imap(_work, jobs)):
            res[j * CHUNK:j * CHUNK + len(r)] = r
    res.flush(); del res
    rng_ = data.state_range(xs, meta, m=4, w=w) if 'range_mean' not in meta else None
    if rng_ is not None:
        meta['range_mean'], meta['range_max'] = rng_[:, 0], rng_[:, 1]
    pickle.dump(dict(meta=meta, calib=(scale, eps), diss=diss, ks=list(ks), m=m, w=w),
                open(out / f'{name}.pkl', 'wb'))
    print(f'{name}: {len(s_all)} windows, {time.time() - t0:.0f} s', flush=True)
    return scale, eps


def part1(root, out):
    for gen in data.GENERATORS:
        xs, meta = data.pure_windows(gen)
        run_dataset(f'P1_{gen}', xs, meta, out)


def part2(root, out):
    for gen in data.GENERATORS:
        calib = pickle.load(open(Path(out) / f'P1_{gen}.pkl', 'rb'))['calib']
        xs, meta = data.switch_windows(gen)
        run_dataset(f'P2_{gen}', xs, meta, out, calib=calib)


def part3(root, out):
    for i, cond in enumerate(sim.CONDITIONS[1:], start=1):
        xs, meta = data.pure_windows('persistence', cond=cond)
        run_dataset(f'P3_c{i}', xs, meta, out)


def part5(root, out):
    for sym in data.SYMBOLS:
        xs, meta = data.real_windows(root, sym)
        run_dataset(f'P5_{sym[1:]}', xs, meta, out)


N_COPIES = 20


def part4(root, out):
    """Surrogates on the reduced grid: each original window, 20 shuffled and 20 IAAFT copies."""
    out = Path(out)
    red_k = [g.KS.index(k) for k in g.REDUCED_KS]
    sources = [(f'P1_{gen}', *data.pure_windows(gen)) for gen in data.GENERATORS] + \
              [(f'P5_{sym[1:]}', *data.real_windows(root, sym)) for sym in data.SYMBOLS]
    for src, xs, meta in sources:
        name = f'P4_{src}'
        if (out / f'{name}.pkl').exists():
            continue
        scale, eps = pickle.load(open(out / f'{src}.pkl', 'rb'))['calib']
        if src.startswith('P1'):
            orig = meta[((meta.end - (g.W - 1)) % 60 == 0) & (meta.end <= g.W - 1 + 60 * 14)]
        else:
            orig = meta.iloc[np.linspace(0, len(meta) - 1, 300).round().astype(int)]
        orig = orig.reset_index(drop=True)
        series, rows = [], []
        for i, (p, t) in enumerate(zip(orig.path, orig.end)):
            v = xs[p][t - g.W + 1:t + 1]
            series.append(v); rows.append(dict(orig=i, kind='original', copy=0, mismatch=0.0))
            for c in range(N_COPIES):
                series.append(surrogates.shuffle(v, [i, c, 1])); rows.append(dict(orig=i, kind='shuffled', copy=c, mismatch=np.nan))
            for c in range(N_COPIES):
                cp, mm = surrogates.iaaft(v, [i, c, 2])
                series.append(cp); rows.append(dict(orig=i, kind='IAAFT', copy=c, mismatch=mm))
        cmeta = pd.DataFrame(rows).assign(path=np.arange(len(series)), end=g.W - 1)
        eps_red = eps[g.REDUCED_DISS][:, red_k]
        run_dataset(name, series, cmeta, out, calib=(scale, eps_red), diss=g.REDUCED_DISS, ks=g.REDUCED_KS)
        orig['endpoint_gap'] = [abs(np.log(xs[p][t]) - np.log(xs[p][t - g.W + 1])) for p, t in zip(orig.path, orig.end)]
        d = pickle.load(open(out / f'{name}.pkl', 'rb')); d['orig'] = orig
        pickle.dump(d, open(out / f'{name}.pkl', 'wb'))


VARIANTS = {'m1': dict(m=1, w=63), 'm2': dict(m=2, w=63), 'w32': dict(m=4, w=32), 'w126': dict(m=4, w=126)}


def sensitivity(root, out):
    targets = np.array(g.REDUCED_KS) / 59
    for vname, v in VARIANTS.items():
        n = v['w'] - (v['m'] - 1) * g.TAU
        ks = tuple(np.maximum(1, np.round(targets * (n - 1))).astype(int))
        for gen in data.GENERATORS:
            xs, meta = data.pure_windows(gen)
            meta = meta[meta.end >= v['w'] - 1]
            run_dataset(f'S_{vname}_P1_{gen}', xs, meta, out, diss=g.REDUCED_DISS, ks=ks, m=v['m'], w=v['w'])
        for sym in data.SYMBOLS:
            xs, meta = data.real_windows(root, sym, w=v['w'])
            run_dataset(f'S_{vname}_P5_{sym[1:]}', xs, meta, out, diss=g.REDUCED_DISS, ks=ks, m=v['m'], w=v['w'])


PARTS = {'P1': part1, 'P2': part2, 'P3': part3, 'P4': part4, 'P5': part5, 'S': sensitivity}

if __name__ == '__main__':
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for part in sys.argv[3:]:
        PARTS[part](root, out)
