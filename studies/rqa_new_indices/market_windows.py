"""63-day windows of the eight training indices, 2003-2014, with the labels the study compares.

Input: data/processed/training_indices_2003_2014/panel.csv, made by
studies/forecasts_on_new_training_indices/prepare_training_data.py. A window needs every scheduled day, so no window
crosses a gap such as the closure of the Pakistani exchange in late 2008. Shortened days are kept."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
PANEL = ROOT / 'data/processed/training_indices_2003_2014/panel.csv'
OUT = ROOT / 'outputs/rqa_measures_on_new_training_indices'
SYMBOLS = '.BSESN .SPX .FCHI .AORD .BVSP .KSE .MXX .OSEAX'.split()
ALREADY_USED = ('.FCHI', '.OSEAX')            # also among the eight indices of the first study
W = 63

# The same dates for every index. The first study's "2011-12 euro crisis" and "calm 2005-06" do not suit these markets:
# Pakistan and India were volatile in 2005-06. Chosen from the volatility level only, before any plot was made.
TURBULENT = {'2008-09 financial crisis': ('2008-09-01', '2009-06-30'), 'sell-off of late 2011': ('2011-08-01', '2011-12-31')}
CALM = {'calm 2013-14': ('2013-01-01', '2014-12-31')}


def load_market(symbol, w=W):
    """Daily rv5 (NaN on unusable days) and one row per window: its last day, labels and HAR terms."""
    f = pd.read_csv(PANEL, usecols=['Symbol', 'date', 'usable', 'rv5', 'bv'], parse_dates=['date'])
    assert set(f.Symbol) == set(SYMBOLS) and f.date.dt.year.max() == 2014
    f = f[f.Symbol == symbol].sort_values('date').reset_index(drop=True)
    ok = f.usable.to_numpy(bool)
    rv = f.rv5.where(ok).to_numpy()
    lrv = np.log(rv)
    ends = np.flatnonzero(np.convolve(ok.astype(int), np.ones(w, int), 'valid') == w) + w - 1
    level = pd.Series(lrv).rolling(22).mean().to_numpy()
    high_cut = np.nanquantile(level[ok], 0.75)
    jump = (f.rv5 - np.minimum(f.rv5, f.bv)).where(ok).to_numpy()
    meta = pd.DataFrame(dict(symbol=symbol, end=ends, date=f.date.to_numpy()[ends], level22=level[ends],
                             high=(level[ends] > high_cut).astype(int),
                             jump_share=[jump[t - w + 1:t + 1].sum() / rv[t - w + 1:t + 1].sum() for t in ends],
                             har1=lrv[ends], har5=[lrv[t - 4:t + 1].mean() for t in ends], har22=level[ends]))
    meta['jump_heavy'] = (meta.jump_share > meta.jump_share.quantile(0.9)).astype(int)
    meta['episode'] = ''
    for name, (a, b) in {**TURBULENT, **CALM}.items():
        meta.loc[meta.date.between(a, b), 'episode'] = name
    meta['quarter'] = meta.date.dt.to_period('Q').astype(str)          # whole quarters are resampled, all indices together
    above = np.nan_to_num(level > high_cut).astype(bool)               # onset: crosses the cut after 20 days below it
    meta['days_from_onset'] = np.nan
    for t0 in (t for t in range(21, len(level)) if above[t] and not above[t - 20:t].any()):
        near = (meta.end - t0).abs() <= 20
        meta.loc[near, 'days_from_onset'] = meta.loc[near, 'end'] - t0
    return rv, meta


def comparisons(meta):
    """{comparison: 1, 0 or -1 (left out) per window}"""
    return {'high vs low volatility': meta.high.to_numpy(),
            'jump-heavy vs rest': meta.jump_heavy.to_numpy(),
            'turbulent vs calm periods': np.where(meta.episode.isin(list(TURBULENT)), 1,
                                                  np.where(meta.episode.isin(list(CALM)), 0, -1))}


def windows_of(rv, ends, w=W):
    return rv[np.asarray(ends)[:, None] - w + 1 + np.arange(w)]
