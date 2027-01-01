"""What all four approaches share: the panel, the forecast days, the scoring blocks, the baselines and the losses."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
PANEL = ROOT / 'data/processed/training_indices_2003_2014/panel.csv'
OUT = ROOT / 'outputs/forecasts_on_new_training_indices'
SYMBOLS = '.BSESN .SPX .FCHI .AORD .BVSP .KSE .MXX .OSEAX'.split()
ALREADY_USED = ('.FCHI', '.OSEAX')       # also among the old eight indices
HISTORY, AHEAD = 126, 5                  # complete days needed before (today included) and after a forecast day
BLOCKS = (2009, 2011, 2013)              # first year of each two-year scoring block


def load_markets(symbols=SYMBOLS):
    panel = pd.read_csv(PANEL, usecols=['Symbol', 'date', 'usable', 'rv5', 'bv', 'rsv'], parse_dates=['date'])
    assert panel.date.dt.year.max() == 2014 and set(panel.Symbol) == set(SYMBOLS)
    return {s: market(panel[panel.Symbol == s].sort_values('date')) for s in symbols}


def market(frame):
    """`t` holds the forecast days as positions in the daily arrays: day t is known, day t + 1 is forecast."""
    ok = frame.usable.to_numpy(bool)
    rv, bv, down = np.where(ok[:, None], frame[['rv5', 'bv', 'rsv']].to_numpy(float), np.nan).T
    t = np.flatnonzero(sliding_window_view(ok, HISTORY + AHEAD).all(1)) + HISTORY - 1
    dates = pd.DatetimeIndex(frame.date)[t]
    m = dict(rv=rv, bv=bv, down=down, t=t, dates=dates,
             target={h: np.mean([rv[t + j] for j in range(1, h + 1)], axis=0) for h in (1, 5)})
    m['blocks'] = []
    for year in BLOCKS:
        score = np.flatnonzero((dates.year >= year) & (dates.year < year + 2))
        fit = np.flatnonzero(t + HISTORY <= t[score[0]])
        m['blocks'].append((year, fit, score))
    return m


def last_days(m, days):
    """(forecast days, days) array of rv5, oldest first, ending today."""
    return m['rv'][m['t'][:, None] - days + 1 + np.arange(days)]


def past_mean(v, t, k):
    return np.mean([v[t - j] for j in range(k)], axis=0)


def baseline_terms(m):
    rv, bv, down, t = m['rv'], m['bv'], m['down'], m['t']
    smooth = np.minimum(rv, bv)
    jump = np.log1p((rv - smooth) / smooth)
    one = np.ones(len(t))
    lrv, ls = np.log(rv), np.log(smooth)
    return {
        'HAR': np.column_stack([one, *(past_mean(lrv, t, k) for k in (1, 5, 22))]),
        'HAR-CJ': np.column_stack([one, *(past_mean(ls, t, k) for k in (1, 5, 22)),
                                   past_mean(jump, t, 1), past_mean(jump, t, 5)]),
        'SHAR': np.column_stack([one, np.log(down[t]), np.log(rv - down)[t],
                                 past_mean(lrv, t, 5), past_mean(lrv, t, 22)]),
    }


def least_squares(X, y, fit):
    """Log forecast for every day, fitted on `fit`, and the training variance of its error."""
    ly = np.log(y)
    coef = np.linalg.lstsq(X[fit], ly[fit], rcond=None)[0]
    log_forecast = X @ coef
    return log_forecast, (ly[fit] - log_forecast[fit]).var()


def training_constant(y, forecast, fit):
    """The one factor on a forecast with the lowest QLIKE on the training days."""
    return np.mean(y[fit] / forecast[fit])


def shuffled_days(fit, score, n, seed=0):
    """For each day, another day of the same part (training or scored) whose input it gets."""
    rng = np.random.default_rng(seed)
    other = np.arange(n)
    for part in (fit, score):
        other[part] = rng.permutation(part)
    return other


def qlike(y, f):
    return y / f - np.log(y / f) - 1


def daily(m, symbol, year, score, h, forecast, **labels):
    """Daily losses of one model on one scoring block. MSE is in units of (1e-4)^2."""
    y = m['target'][h][score]
    return pd.DataFrame(dict(symbol=symbol, year=year, h=h, **labels, date=m['dates'][score], actual=y,
                             forecast=forecast, qlike=qlike(y, forecast), mse=(y - forecast) ** 2 * 1e8))


def save(frame, name):
    """Without the losses, which `load` computes again, and with compact types, so that millions of rows stay small."""
    OUT.mkdir(parents=True, exist_ok=True)
    frame = frame.drop(columns=['qlike', 'mse'], errors='ignore')
    words = [c for c in frame.columns if isinstance(frame[c].iloc[0], str)]
    frame = frame.astype({c: 'category' for c in words} | ({'forecast': 'float32'} if 'forecast' in frame else {}))
    frame.to_pickle(OUT / name, compression={'method': 'gzip', 'compresslevel': 1})


def load(name):
    frame = pd.read_pickle(OUT / f'{name}.pkl.gz')
    if 'forecast' in frame:
        y, f = frame.actual.to_numpy(float), frame.forecast.to_numpy(float)
        frame = frame.assign(qlike=qlike(y, f), mse=(y - f) ** 2 * 1e8)
    return frame
