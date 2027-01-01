"""What does the microstate entropy rule react to, how full are its plots, and what does it do with noise?

    python simulation_check.py

Uses the simulated regimes of the first study, which differ in one thing only: the level, the persistence or the jumps of
volatility. Also white noise (no time order at all), and the persistence regimes with jumps or measurement noise added."""
import pickle

import numpy as np
import pandas as pd

import compute_measures as cm
import market_windows as mw
import threshold_rules as tr
from geobench import sim
from rqadesc import data

BETAS = tr.FEW_BETAS


def regime_windows(generator, condition=None, every=2):
    xs, meta = data.pure_windows(generator, cond=condition)
    meta = meta.iloc[::every].reset_index(drop=True)
    return np.concatenate([mw.windows_of(xs[p], g.end.to_numpy()) for p, g in meta.groupby('path', sort=True)]), meta


def white_noise(n=1000):
    """Independent log-normal days with the same spread of log-volatility as the persistence regimes."""
    return 0.012 ** 2 * np.exp(2 * np.random.default_rng(5).normal(0, 0.5, (n, 63))), \
        pd.DataFrame(dict(regime=0, cluster=np.arange(n) // 50))


def main():
    out = mw.OUT / 'simulation_check'
    out.mkdir(parents=True, exist_ok=True)
    cm.warm_up()
    sets = {g: regime_windows(g) for g in data.GENERATORS}
    sets['white noise'] = white_noise()
    for c in sim.CONDITIONS[1:]:
        sets[f'persistence with {c["name"]}'] = regime_windows('persistence', c, every=4)
    with cm.pool() as ex:
        for name, (win, meta) in sets.items():
            file = out / f'{name.replace("%", " percent").replace("/", " per ")}.pkl'
            if file.exists():
                continue
            win = win / np.median(win)
            pick = cm.chosen(ex, win, BETAS)
            full, full_beta = cm.mean_rates(pick)
            values = cm.measure(ex, win, cm.calibrate(win, full, BETAS), full, full_beta, BETAS)
            pickle.dump(dict(meta=meta, chosen=pick, values=values, full=full), open(file, 'wb'))
            print(f'{name}: {len(win)} windows, average chosen recurrence rate {full:.3f}', flush=True)


if __name__ == '__main__':
    main()
