"""Score all 50 (m, tau) pairs, to see why no selection method beat fixed m = 4, tau = 1.

Real data: the 8 European indices, 2003-2014 only (training file). No recurrence plot and no beta here:
the forecast is the average outcome of the 25 past states closest in log volatility (Euclidean), looking
back 126 days. Compared with HAR, yesterday's value, the training average, and the same neighbour forecast
on day/week/month averages. About 5 minutes on 4 cores.

Run: python all_embedding_pairs.py     Results: outputs/all_embedding_pairs/
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path.insert(0, str(ROOT / 'src'))
from learned_beta_plots import data as D
from parameter_selection import common as C

OUT = ROOT / 'outputs/all_embedding_pairs'
PAIRS = C.uniform_grid(126, 6, 22)
NEIGHBOURS, GAP = 25, 23          # neighbours averaged; days a neighbour must lie in the past


def qlike(actual, forecast):
    r = actual / forecast
    return r - np.log(r) - 1


def score_market(symbol):
    """One row per fold and state choice: training CRPS and QLIKE, and QLIKE and CRPS on the scored years."""
    frame = D.load_panel(ROOT / 'data/processed/european_indices').loc[symbol]
    x, mk = frame.rv5.to_numpy(float), D.market_windows(frame)
    day, y, averages = mk['origins'], mk['y'], mk['har_x'][:, 1:]
    rows = []
    for fold, fit, score in D.expanding_folds(mk):
        P = C.pairwise_lag0(x, scale=float(np.median(x[day[fit]])))
        fit_day, past = day[fit], np.unique(np.r_[fit, score])
        enough = ((fit_day[:, None] - fit_day[None]) >= GAP).sum(1) >= 60

        def losses(distance, q_day, ref_day, q_y, ref_y):
            e = C.analogue_losses(distance, q_day, ref_day, q_y, ref_y, k=NEIGHBOURS, theiler_excl=GAP)
            return e['crps_daily'].mean(), e['qlike_daily'].mean()

        def add(name, m, tau, fit_distance, score_distance):
            train = losses(fit_distance, fit_day[enough], fit_day, y[fit][enough], y[fit])
            test = losses(score_distance, day[score], day[past], y[score], y[past])
            rows.append(dict(symbol=symbol, fold=fold, state=name, m=m, tau=tau, train_crps=train[0],
                             train_qlike=train[1], qlike=test[1], crps=test[0]))

        for m, tau in PAIRS:
            lags = C.lags_for(m, tau)
            add('lags', m, tau, C.lag_set_distances(P, fit_day[enough], fit_day, lags),
                C.lag_set_distances(P, day[score], day[past], lags))
        gap = lambda a, b: ((a[:, None] - b[None])**2).mean(-1)
        add('day, week and month averages', 0, 0, gap(averages[fit][enough], averages[fit]),
            gap(averages[score], averages[past]))
        har = np.exp(D.fit_har_log_pred(mk['har_x'], y, fit))[score]
        for name, forecast in (('HAR', har), ("yesterday's value", mk['win'][score, -1]),
                               ('training average', np.full(len(score), y[fit].mean()))):
            rows.append(dict(symbol=symbol, fold=fold, state=name, m=0, tau=0,
                             qlike=qlike(y[score], forecast).mean()))
    return rows


def summarise(table):
    """Average QLIKE (lower is better) of each way to choose (m, tau). Markets and folds count equally."""
    lags = table[table.state == 'lags']
    test = lags.pivot(index=['symbol', 'fold'], columns=['m', 'tau'], values='qlike')
    out = {'fixed (4, 1)': test[(4, 1)].mean(), 'best pair in hindsight': test.mean().min(),
           'median pair': test.mean().median()}
    for loss in ('train_crps', 'train_qlike'):
        train = lags.pivot(index=['symbol', 'fold'], columns=['m', 'tau'], values=loss)
        out[f'lowest {loss}, each market'] = np.mean([test.loc[i, train.loc[i].idxmin()] for i in test.index])
        pooled = train.div(train.min(axis=1), axis=0).groupby('fold').mean().idxmin(axis=1)
        out[f'lowest {loss}, markets pooled'] = np.mean([test.loc[i, pooled[i[1]]] for i in test.index])
    out.update(table[table.state != 'lags'].groupby('state').qlike.mean())
    return pd.Series(out, name='QLIKE').sort_values()


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        table = pd.DataFrame(sum(pool.map(score_market, D.SYMBOLS), []))
    table.to_csv(OUT / 'all_pairs.csv', index=False)
    summary = summarise(table)
    summary.to_csv(OUT / 'summary.csv')
    print(summary.round(4).to_string())
