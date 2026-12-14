"""Add-on: line-based K2 (Thiel et al. 2003; same definition as recplay.rqa.k2_lines) for every stored dataset.

K2 = minus the slope of ln C_l over l = 1..6, where C_l is the share of off-diagonal pairs that stay recurrent for
l consecutive steps along a diagonal. Points with fewer than 10 counts are dropped; fewer than 3 usable points
means K2 cannot be estimated, and the window gets the no-structure value -ln RR (as in DETPredictability).

    python -m rqadesc.k2 <repo_root> <results_dir> [name prefix ...]
writes K2_<name>.npy (windows x dissimilarities x rules x levels, float32) and K2ok_<name>.npy (estimable or not)
next to each <name>.npy, after checking that the rebuilt states reproduce the stored RR and L."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from geobench import sim
from . import data, geometry as g, surrogates
from .run import build_states, CHUNK, PROCS, N_COPIES, VARIANTS

LS = np.arange(1, 7)
MIN_COUNT = 10


def k2_batch(R):
    """K2 for a batch of plots (B, n, n) bool. Uses both triangles, so it also works for FAN plots."""
    B, n, _ = R.shape
    cnt = np.empty((B, len(LS))); pairs = np.empty(len(LS))
    A = R
    for i, l in enumerate(LS):
        if l > 1:
            A = A[:, :-1, :-1] & R[:, l - 1:, l - 1:]
        m = n - l + 1
        cnt[:, i] = A.sum((1, 2)); pairs[i] = m * m - m
    w = (cnt >= MIN_COUNT).astype(float)
    y = np.log(np.maximum(cnt, 1) / pairs)
    sw = w.sum(1)
    xm = (w * LS).sum(1) / np.maximum(sw, 1); ym = (w * y).sum(1) / np.maximum(sw, 1)
    sxx = (w * (LS - xm[:, None]) ** 2).sum(1); sxy = (w * (LS - xm[:, None]) * (y - ym[:, None])).sum(1)
    k2 = -np.divide(sxy, sxx, out=np.full(B, np.nan), where=sxx > 0)
    rr = R.sum((1, 2)) / (n * (n - 1))
    fallback = -np.log(np.maximum(rr, 1 / (n * (n - 1))))
    return np.where(sw >= 3, k2, fallback), sw >= 3


def compute(s, eps_fixed, diss, ks):
    out = np.empty((len(s), len(diss), len(g.RULES), len(ks)), np.float32)
    ok = np.empty(out.shape, bool)
    for di, d in enumerate(diss):
        for ri, li, R in g.plots(g.dissimilarity(s, d), eps_fixed[di], ks):
            out[:, di, ri, li], ok[:, di, ri, li] = k2_batch(R)
    return out, ok


def _iaaft(args):
    v, seed = args
    return surrogates.iaaft(v, seed)[0]


def _work(args):
    return compute(*args)


def series_for(root, res, name):
    """Rebuild the input series of a stored dataset (same generators and seeds as run.py)."""
    parts = name.split('_')
    if name.startswith('P1_'):
        return data.pure_windows(parts[1])[0]
    if name.startswith('P2_'):
        return data.switch_windows(parts[1])[0]
    if name.startswith('P3_c'):
        return data.pure_windows('persistence', cond=sim.CONDITIONS[int(parts[1][1:])])[0]
    if name.startswith('P5_'):
        return data.real_windows(root, '.' + parts[1])[0]
    if name.startswith('S_'):
        v = VARIANTS[parts[1]]
        return data.pure_windows(parts[3])[0] if parts[2] == 'P1' else data.real_windows(root, '.' + parts[3], w=v['w'])[0]
    if name.startswith('P4_'):
        src = name[3:]
        xs = data.pure_windows(src.split('_')[1])[0] if src.startswith('P1') else data.real_windows(root, '.' + src.split('_')[1])[0]
        orig = pickle.load(open(Path(res) / f'{name}.pkl', 'rb'))['orig']
        wins = [xs[p][t - g.W + 1:t + 1] for p, t in zip(orig.path, orig.end)]
        with Pool(PROCS) as pool:
            ia = pool.map(_iaaft, [(v, [i, c, 2]) for i, v in enumerate(wins) for c in range(N_COPIES)], chunksize=50)
        series = []
        for i, v in enumerate(wins):
            series.append(v)
            series += [surrogates.shuffle(v, [i, c, 1]) for c in range(N_COPIES)]
            series += ia[i * N_COPIES:(i + 1) * N_COPIES]
        return series
    raise ValueError(name)


def run_one(root, res, name):
    res = Path(res)
    if (res / f'K2_{name}.npy').exists():
        return
    d = pickle.load(open(res / f'{name}.pkl', 'rb'))
    t0 = time.time()
    xs = series_for(root, res, name)
    s = build_states(xs, d['meta'], d['calib'][0], d['m'], d['w'])
    jobs = [(s[i:i + CHUNK], d['calib'][1], d['diss'], d['ks']) for i in range(0, len(s), CHUNK)]
    with Pool(PROCS) as pool:
        parts = list(pool.imap(_work, jobs))
    np.save(res / f'K2ok_{name}.npy', np.concatenate([p[1] for p in parts]))
    np.save(res / f'K2_{name}.npy', np.concatenate([p[0] for p in parts]))
    # integrity: the rebuilt states must reproduce the stored measures (RR and L) on a few windows
    stored = np.load(res / f'{name}.npy', mmap_mode='r')
    idx = np.linspace(0, len(s) - 1, 8).round().astype(int)
    chk = g.compute(s[idx], d['calib'][1], d['diss'], d['ks'])
    cols = [g.METRICS.index('RR'), g.METRICS.index('L')]
    err = np.nanmax(np.abs(chk[..., cols] - np.asarray(stored[idx])[..., cols]))
    if not err < 1e-4:
        raise ValueError(f'{name}: rebuilt states do not match the stored results (max diff {err})')
    print(f'K2_{name}: {len(s)} windows, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    root, res = Path(sys.argv[1]), Path(sys.argv[2])
    prefixes = sys.argv[3:] or ['P1_', 'P2_', 'P3_', 'P5_', 'P4_', 'S_']
    names = sorted(p.stem for p in res.glob('*.pkl'))
    for pre in prefixes:
        for name in names:
            if name.startswith(pre):
                run_one(root, res, name)
