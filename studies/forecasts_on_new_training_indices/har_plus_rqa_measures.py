"""Approach 1: HAR, HAR-CJ or SHAR plus RQA measures of the recent plot, in one linear regression.

    python har_plus_rqa_measures.py

Six measures from each plot at a 10% recurrence rate, for 32, 63 and 126 days, and the two measure pairs chosen earlier
on the old indices. Every β plot is made averaged and two-direction. Takes about 10 minutes on 4 cores. Needs numba."""
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
import pandas as pd

import forecast_setup as fs
from geobench_twoway.arms import beta_batch, cells
from harrqa.features import shuffle_within, window_stats
from rqadesc import geometry
from rqadesc_twoway import kernel

M = 4
WINDOWS = (32, 63, 126)
SIX = ['DET', 'L', 'Lmax', 'ENTR', 'LAM', 'TT']
COLUMNS = ['RR', 'DET', 'L', 'Lmax', 'ENTR', 'LAM', 'TT', 'LAM_h', 'TT_h', 'one-way share']
PLOTS = [('Euclidean (raw)', 'no β'), ('Euclidean (log)', 'no β'),
         *((f'β = {b}', v) for v in ('averaged', 'two-direction') for b in (0, 1, 4, 5))]
PAIRS = {'pair: LAM + one-way share, FAN': ('FAN', ['LAM', 'one-way share']),
         'pair: DET + LAM, fixed recurrence rate': ('rate', ['DET', 'LAM'])}


def distance(s, plot, version):
    if plot == 'Euclidean (raw)':
        return geometry.dissimilarity(s, 0)
    if plot == 'Euclidean (log)':
        return geometry.dissimilarity(s, 1)
    beta = float(plot.split('= ')[1])
    if version == 'two-direction':
        return beta_batch(s, beta)
    f = np.log(s) if beta == 1 else s ** (beta - 1) / (beta - 1)
    return 0.5 * np.einsum('bijk,bijk->bij', s[:, :, None] - s[:, None], f[:, :, None] - f[:, None])


def recurrences(D, rule, neighbours=None):
    """'rate' without neighbours: 10% recurrence rate. Otherwise the earlier pairs' settings (6 neighbours a day)."""
    n = D.shape[1]
    Dm = D.copy()
    Dm[:, np.eye(n, dtype=bool)] = np.inf
    if rule == 'FAN':
        return np.argsort(np.argsort(Dm, 1, kind='stable'), 1, kind='stable') < neighbours
    c = cells(D)
    if neighbours is None:
        return Dm <= np.quantile(c, 0.10, axis=1)[:, None, None]
    count = round(neighbours * n / 2) * (c.shape[1] // (n * (n - 1) // 2))
    return Dm <= np.sort(c, 1)[:, count - 1][:, None, None]


def measures(win, plot, version, rule='rate', neighbours=None, batch=200):
    out = []
    for i in range(0, len(win), batch):
        w = win[i:i + batch]
        s = np.lib.stride_tricks.sliding_window_view(w / np.median(w, 1, keepdims=True), M, axis=1)
        R = recurrences(distance(s, plot, version), rule, neighbours)
        out.append(kernel.measures(R, R, R)[:, :len(COLUMNS)])
    return np.concatenate(out)


def all_features(m, seed):
    """{(measures, plot, version, days): {'real': ..., 'days shuffled inside the window': ...}}"""
    out = {}
    six = [COLUMNS.index(k) for k in SIX]
    for days in WINDOWS:
        win = fs.last_days(m, days)
        inputs = {'real': win, 'days shuffled inside the window': shuffle_within(win, seed)}
        for plot, version in PLOTS:
            out['six measures', plot, version, days] = {k: measures(w, plot, version)[:, six] for k, w in inputs.items()}
        if days == 63:
            for name, (rule, pair) in PAIRS.items():
                cols = [COLUMNS.index(k) for k in pair]
                for version in ('averaged', 'two-direction'):
                    out[name, 'β = 1', version, days] = {k: measures(w, 'β = 1', version, rule, 6)[:, cols]
                                                         for k, w in inputs.items()}
    return out


def run_market(symbol):
    start = time.time()
    m = fs.load_markets([symbol])[symbol]
    features = all_features(m, fs.SYMBOLS.index(symbol))
    stats = window_stats(fs.last_days(m, 63))
    base, n, rows = fs.baseline_terms(m), len(m['t']), []
    yesterday = m['rv'][m['t']]
    for h in (1, 5):
        y = m['target'][h]
        for year, fit, score in m['blocks']:
            other = fs.shuffled_days(fit, score, n)

            def add(name, X, extra, **labels):
                if extra is not None:
                    mu, sd = extra[fit].mean(0), extra[fit].std(0)
                    X = np.column_stack([X, (extra - mu) / np.where(sd > 0, sd, 1)])
                log_forecast, s2 = fs.least_squares(X, y, fit)
                f = np.exp(log_forecast + s2 / 2)
                rows.append(fs.daily(m, symbol, year, score, h, f[score], baseline=name, **labels))
                return f

            plain = dict(measures='', plot='', version='', days=0)
            for name, X in base.items():
                f = add(name, X, None, kind='baseline', **plain)
                if name == 'HAR':
                    for label, g in (('HAR times a constant', f), ('yesterday', yesterday),
                                     ('yesterday times a constant', yesterday)):
                        c = fs.training_constant(y, g, fit) if 'constant' in label else 1.0
                        rows.append(fs.daily(m, symbol, year, score, h, c * g[score], baseline=label,
                                             kind='baseline', **plain))
                add(name, X, stats, kind='window statistics', **plain)
                for (what, plot, version, days), F in features.items():
                    labels = dict(measures=what, plot=plot, version=version, days=days)
                    add(name, X, F['real'], kind='real', **labels)
                    add(name, X, F['real'][other], kind='shuffled', **labels)
                    add(name, X, F['days shuffled inside the window'], kind='days shuffled inside the window', **labels)
                    if what != 'six measures':
                        add(name, X, np.column_stack([stats, F['real']]), kind='window statistics + real', **labels)
    print(f'{symbol} done in {time.time() - start:.0f} s', flush=True)
    return pd.concat(rows, ignore_index=True)


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool:
        forecasts = pd.concat(pool.map(run_market, fs.SYMBOLS), ignore_index=True)
    for h, name in ((1, 'next_day'), (5, 'next_five_days')):
        fs.save(forecasts[forecasts.h == h], f'har_plus_rqa_measures_{name}.pkl.gz')
