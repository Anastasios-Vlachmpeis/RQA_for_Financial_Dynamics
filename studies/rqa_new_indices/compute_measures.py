"""All measures of every window of the eight training indices, for every rule, dissimilarity and β version.

    python compute_measures.py

First finds the recurrence rate that microstate entropy chooses, then makes all plots, including the other rules at that
same average rate ("equally full"). Writes one file per index to outputs/.../measures. Needs numba."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

import market_windows as mw
import threshold_rules as tr

CHUNK, PROCS, CALIBRATION = 100, 4, 600


def _choose(args):
    win, betas, m = args
    D = tr.distances(tr.states(win, m), betas)
    return np.stack([tr.chosen_by_entropy(D[v]) for v in tr.VERSIONS], 1).astype(np.float32)


def _measure(args):
    win, betas, m, radius, shares, full, full_beta = args
    D = tr.distances(tr.states(win, m), betas)
    return np.stack([tr.measure_windows(D[v], radius[i], shares, full, full_beta[i]) for i, v in enumerate(tr.VERSIONS)], 1)


def pool():
    return ProcessPoolExecutor(PROCS, mp_context=get_context('fork'))


def chosen(ex, win, betas=tr.BETAS, m=4):
    """(windows, versions, dissimilarities, 4): recurrence rate chosen by entropy, the entropy, and its 99% plateau."""
    return np.concatenate(list(ex.map(_choose, [(win[i:i + CHUNK], betas, m) for i in range(0, len(win), CHUNK)])))


def calibrate(win, full, betas=tr.BETAS, m=4):
    pick = np.random.default_rng(0).choice(len(win), min(CALIBRATION, len(win)), replace=False)
    D = tr.distances(tr.states(win[pick], m), betas)
    return np.stack([tr.radii(D[v], tr.SHARES, full) for v in tr.VERSIONS])


def measure(ex, win, radius, full, full_beta, betas=tr.BETAS, m=4):
    """(windows, versions, dissimilarities, plots, measures)"""
    jobs = [(win[i:i + CHUNK], betas, m, radius, tr.SHARES, full, full_beta) for i in range(0, len(win), CHUNK)]
    return np.concatenate(list(ex.map(_measure, jobs)))


def warm_up():
    """Compile once in the parent, so that the workers inherit the compiled code."""
    w = np.exp(np.random.default_rng(0).normal(size=(2, 63)))
    _choose((w, tr.FEW_BETAS, 4))
    r = calibrate(w, .4, tr.FEW_BETAS)
    _measure((w, tr.FEW_BETAS, 4, r, tr.SHARES, .4, np.full((2, 2 + len(tr.FEW_BETAS)), .4)))


def mean_rates(rates, betas=tr.BETAS):
    """One average rate over all windows, β and versions, and one per version and dissimilarity."""
    return float(rates[:, :, 2:, 0].mean()), rates[..., 0].mean(0).astype(float)


def main():
    out = mw.OUT / 'measures'
    out.mkdir(parents=True, exist_ok=True)
    warm_up()
    with pool() as ex:
        data = {}
        for s in mw.SYMBOLS:
            rv, meta = mw.load_market(s)
            win = mw.windows_of(rv / np.nanmedian(rv), meta.end)
            assert np.isfinite(win).all() and (win > 0).all()
            data[s] = win, meta, chosen(ex, win)
        full, full_beta = mean_rates(np.concatenate([d[2] for d in data.values()]))
        print(f'average recurrence rate chosen by microstate entropy: {full:.3f}', flush=True)
        for s, (win, meta, pick) in data.items():
            t0 = time.time()
            radius = calibrate(win, full)
            np.save(out / f'{s[1:]}.npy', measure(ex, win, radius, full, full_beta))
            np.save(out / f'{s[1:]}_chosen_by_entropy.npy', pick)
            pickle.dump(dict(meta=meta, radius=radius, full=full, full_beta=full_beta), open(out / f'{s[1:]}.pkl', 'wb'))
            print(f'{s}: {len(win)} windows, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
