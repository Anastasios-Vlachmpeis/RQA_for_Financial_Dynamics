"""Run the RQA measures study with two-direction β plots: same data, seeds, windows and parts as rqadesc.run, with K2
computed in the same pass. Use an output folder of its own: finished datasets are skipped if their file exists.

    python -m rqadesc_twoway.run <repo_root> <out_dir> P1|P2|P3|P4|P5|S ...
    python -m rqadesc_twoway.run <repo_root> <out_dir> tables <tables_dir>"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import pickle
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from rqadesc import data, k2summary, run as averaged_run, summarise
from rqadesc_twoway import geometry as g

CHUNK, PROCS = 100, 4


def _work(args):
    return g.compute(*args)


def run_dataset(name, xs, meta, out, calib=None, diss=None, ks=g.KS, m=g.M, w=g.W, calib_n=600):
    """rqadesc.run.run_dataset with the two-direction geometry; also writes K2_<name>.npy and K2ok_<name>.npy."""
    out = Path(out)
    if (out / f'{name}.pkl').exists():
        return pickle.load(open(out / f'{name}.pkl', 'rb'))['calib']
    diss = list(range(len(g.DISS))) if diss is None else list(diss)
    meta = meta.reset_index(drop=True)
    t0 = time.time()
    scale = np.nanmedian(np.concatenate(xs)) if calib is None else calib[0]
    s = averaged_run.build_states(xs, meta, scale, m, w)
    if not (np.isfinite(scale) and np.isfinite(s).all() and (s > 0).all()):
        raise ValueError(f'{name}: states must be finite and positive (scale {scale})')
    if calib is None:
        pick = np.random.default_rng(0).choice(len(s), min(calib_n, len(s)), replace=False)
        eps = g.calibrate(s[pick], diss, ks)
    else:
        eps = calib[1]
    if not np.isfinite(eps).all():
        raise ValueError(f'{name}: calibration failed')
    shape = (len(s), len(diss), len(g.RULES), len(ks))
    res = np.lib.format.open_memmap(out / f'{name}.npy', mode='w+', dtype=np.float32, shape=(*shape, len(g.METRICS)))
    k2, ok = np.empty(shape, np.float32), np.empty(shape, bool)
    jobs = [(s[i:i + CHUNK], eps, diss, ks) for i in range(0, len(s), CHUNK)]
    with get_context('fork').Pool(PROCS) as pool:
        for j, r in enumerate(pool.imap(_work, jobs)):
            part = slice(j * CHUNK, j * CHUNK + len(r))
            res[part], k2[part], ok[part] = r[..., :-2], r[..., -2], r[..., -1] > 0
    res.flush(); del res
    np.save(out / f'K2_{name}.npy', k2); np.save(out / f'K2ok_{name}.npy', ok)
    if 'range_mean' not in meta:
        rng_ = data.state_range(xs, meta, m=4, w=w)
        meta['range_mean'], meta['range_max'] = rng_[:, 0], rng_[:, 1]
    pickle.dump(dict(meta=meta, calib=(scale, eps), diss=diss, ks=list(ks), m=m, w=w), open(out / f'{name}.pkl', 'wb'))
    print(f'{name}: {len(s)} windows, {time.time() - t0:.0f} s', flush=True)
    return scale, eps


averaged_run.run_dataset = run_dataset                     # the parts (data, seeds, surrogates) stay as they were
averaged_run.g = summarise.g = k2summary.g = g


def tables(res, out):
    for part in ('P1', 'P2', 'P3', 'P4', 'P5', 'S', 'FAN'):
        summarise.main(res, out, [part])
    k2summary.main(res, res, out)


if __name__ == '__main__':
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    g.compute(np.exp(np.random.default_rng(0).normal(size=(1, 60, 4))), np.ones((2, len(g.KS))), [0, 1])  # compile once
    if sys.argv[3] == 'tables':
        tables(out, Path(sys.argv[4]))
    else:
        for part in sys.argv[3:]:
            averaged_run.PARTS[part](root, out)
