"""Phase B: real data (Oxford–Man rv5, 8 indices). Development folds within 2003–2014, or a holdout split.
Run: python -m geobench.phase_b <repo_root> <out_dir> dev|holdout [market ...]   (src on the path)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view

from geobench import arms, readers, rqa, stats

SYMBOLS = '.AEX .BFX .FCHI .FTSE .GDAXI .IBEX .OSEAX .SSMI'.split()
SEEDS, HORIZON = range(5), 5
HIGH_Q, JUMP_Q = 0.75, 0.90
SHUFFLED = ('Shuffled (control)', 'global')
DEV_FOLDS = (2009, 2011, 2013)                 # score two years from each, fit on everything before
HOLDOUT = {'validation': (2015, 2016), 'test': (2017, 2019)}


def load(root, years):
    """Development reads train.csv (2003–2014) only; holdout reads the continuous 2003–2019 panel (geobench.panel)."""
    cols = ['Symbol', 'date', 'regular_session', 'rv5', 'bv']
    name = 'train.csv' if years[1] <= 2014 else 'panel_2003_2019.csv'
    panel = pd.read_csv(root / 'data/processed/european_indices' / name, usecols=cols, parse_dates=['date'])
    panel = panel.loc[panel.date.dt.year.between(*years)]
    return panel.set_index(['Symbol', 'date']).sort_index()


def market_samples(frame):
    """Days t whose 63-session history and next HORIZON sessions are all regular with positive finite rv5 and bv."""
    ok = frame.regular_session.astype(bool) & (frame[['rv5', 'bv']] > 0).all(axis=1)
    rv = frame.rv5.where(ok).to_numpy()
    bv = frame.bv.where(ok).to_numpy()
    good = np.isfinite(rv) & np.isfinite(bv)
    span = sliding_window_view(good, arms.W + HORIZON).all(axis=1)
    ends = np.flatnonzero(span) + arms.W - 1
    return rv, bv, ends, frame.index[ends]


def make_labels(rv, bv, ends, fit):
    """B1 onset and B2 jump-cluster labels; thresholds from the fit days only."""
    lrv = np.log(rv)
    level = np.array([lrv[t - 21:t + 1].mean() for t in ends])                 # 22-day mean log rv5 at t
    ahead_level = np.stack([[lrv[t + h - 21:t + h + 1].mean() for t in ends] for h in range(1, HORIZON + 1)])
    high = np.quantile(level[fit], HIGH_Q)
    onset = np.where(level <= high, (ahead_level > high).any(0).astype(int), -1)
    rj = (rv - np.minimum(rv, bv)) / rv
    jump_cut = np.nanquantile(rj[:ends[fit].max() + 1], JUMP_Q)               # every training day
    jumps = np.stack([rj[ends + h] for h in range(1, HORIZON + 1)]).max(0)
    return {'B1 onset': onset, 'B2 jump cluster': (jumps > jump_cut).astype(int)}


def splits(dates, ends, mode):
    """(name, fit, score) index arrays. Fit windows end at least W + HORIZON sessions before scoring starts."""
    out = []
    if mode == 'dev':
        for year in DEV_FOLDS:
            score = np.flatnonzero((dates.year >= year) & (dates.year < year + 2))
            fit = np.flatnonzero(ends < ends[score[0]] - arms.W - HORIZON)
            out.append((str(year), fit, score))
    else:
        # one fit on 2003-2014 (ending W + HORIZON sessions before validation starts), scoring validation and
        # test together; the notebook reports the two periods separately
        score = np.flatnonzero((dates.year >= HOLDOUT['validation'][0]) & (dates.year <= HOLDOUT['test'][1]))
        fit = np.flatnonzero((dates.year <= 2014) & (ends < ends[score[0]] - arms.W - HORIZON))
        out.append(('holdout', fit, score))
    return out


def run_market(symbol, panel, out, mode):
    path = out / f'{mode}_{symbol.strip(".")}.pkl'
    if path.is_file():
        return pd.read_pickle(path)
    t0 = time.time()
    rv, bv, ends, dates = market_samples(panel.loc[symbol])
    side = readers.har_terms(rv, ends)
    rows, probs = [], []
    images_all = {}
    for arm in arms.ARMS:
        images_all[arm] = arms.plots(rv, ends, arm)
    feats_all = {arm: rqa.rqa_batch(im.astype(bool)) for arm, im in images_all.items()}
    for fold, fit_all, score_all in splits(dates, ends, mode):
        labels = make_labels(rv, bv, ends, fit_all)
        rng = np.random.default_rng(int(fold) if fold.isdigit() else len(fold))
        base = images_all[('Euclidean (log)', 'global')]
        shuffled = base.copy()
        for part in (fit_all, score_all):
            shuffled[part] = base[rng.permutation(part)]
        shuffled_feats = rqa.rqa_batch(shuffled.astype(bool))
        for task, y in labels.items():
            valid = y >= 0
            fit_v, score = fit_all[valid[fit_all]], score_all[valid[score_all]]
            train = fit_v
            yy = np.where(y >= 0, y, 0).astype(float)
            key = dict(symbol=symbol, fold=fold, task=task)
            p = readers.logistic_reader(side, yy, train, score)
            probs.append(pd.DataFrame(key | dict(reader='HAR only (logistic)', dissimilarity='none',
                                                 threshold='none', i=score, date=dates[score], y=yy[score], p=p)))
            for arm in arms.ARMS + [SHUFFLED]:
                images = shuffled if arm == SHUFFLED else images_all[arm]
                feats = shuffled_feats if arm == SHUFFLED else feats_all[arm]
                res = {'RQA + HAR (logistic)': readers.logistic_reader(np.column_stack([side, feats]), yy, train, score)}
                cnn = [readers.cnn_reader(images, side, yy, train, score, seed) for seed in SEEDS]
                res['CNN + HAR'] = np.mean(cnn, axis=0)
                for reader, p in res.items():
                    probs.append(pd.DataFrame(key | dict(reader=reader, dissimilarity=arm[0], threshold=arm[1],
                                                         i=score, date=dates[score], y=yy[score], p=p)))
                for seed, p in enumerate(cnn):
                    rows.append(key | dict(reader='CNN + HAR', seed=seed, dissimilarity=arm[0], threshold=arm[1],
                                           log_loss=stats.log_loss(yy[score], p).mean()))
    result = dict(probs=pd.concat(probs, ignore_index=True), seeds=pd.DataFrame(rows))
    pd.to_pickle(result, path)
    print(f'{symbol} {mode}: {time.time() - t0:.0f} s', flush=True)
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    root, out, mode = Path(sys.argv[1]), Path(sys.argv[2]) / 'phase_b', sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    years = (2003, 2014) if mode == 'dev' else (2003, 2019)
    panel = load(root, years)
    for symbol in sys.argv[4:] or SYMBOLS:
        run_market(symbol, panel, out, mode)
