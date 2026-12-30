"""Is the one-way share (ASYM) more than the spread of volatility inside the window? Compares it with the plain standard
deviation of log-volatility over the same 63 states, on the simulated persistence windows and on the real windows.

    python -m rqadesc_twoway.spread <repo_root> <results_dir> <tables_dir>"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from rqadesc import data, run
from rqadesc_twoway import geometry as g

BETAS, K = ('β = 0', 'β = 1', 'β = 4'), 6


def rows(name, xs, res):
    d = pickle.load(open(res / f'{name}.pkl', 'rb'))
    r = np.load(res / f'{name}.npy', mmap_mode='r')
    states = np.log(run.build_states(xs, d['meta'], d['calib'][0], g.M, g.W))
    newest = states[:, :, -1] if states.shape[1] > states.shape[2] else states[:, -1, :]
    sd, meta, names = newest.std(axis=1), d['meta'], [str(x) for x in g.DISS]
    sim = name.startswith('P1')
    for rule in ('fixed recurrence rate', 'FAN'):
        for b in BETAS:
            a = np.asarray(r[:, names.index(b), g.RULES.index(rule), list(g.KS).index(K), list(g.METRICS).index('ASYM')])
            yield dict(dataset=name, rule=rule, diss=b, rho=spearmanr(a, sd)[0],
                       auc_asym=roc_auc_score(meta.regime, a) if sim else np.nan, auc_sd=roc_auc_score(meta.regime, sd) if sim else np.nan)


if __name__ == '__main__':
    root, res, out = map(Path, sys.argv[1:4])
    sets = [('P1_persistence', data.pure_windows('persistence')[0])] + [(f'P5_{s[1:]}', data.real_windows(root, s)[0]) for s in data.SYMBOLS]
    pd.DataFrame([x for n, xs in sets for x in rows(n, xs, res)]).to_csv(out / 'spread_check.csv', index=False)
