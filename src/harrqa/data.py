"""Panels, forecast origins and targets. Development reads train.csv (2003-2014) only; the holdout reads the
continuous 2003-2019 panel (geobench.panel)."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

SYMBOLS = '.AEX .BFX .FCHI .FTSE .GDAXI .IBEX .OSEAX .SSMI'.split()
W = 63                    # plot window and history needed at an origin (covers the 22-day HAR term)
HORIZONS = (1, 5)
H_MAX = max(HORIZONS)
DEV_SCORE = (2009, 2014)  # origins scored in development; the fit always starts in 2003
HOLDOUT_SCORE = (2015, 2019)
REFIT_EVERY = 21          # sessions between refits (expanding window)


def load(root, mode):
    """mode 'dev': train.csv, 2003-2014. mode 'holdout': panel_2003_2019.csv, 2003-2019."""
    name, last = ('train.csv', 2014) if mode == 'dev' else ('panel_2003_2019.csv', 2019)
    p = pd.read_csv(root / name, usecols=['Symbol', 'date', 'regular_session', 'rv5', 'bv', 'rsv'],
                    parse_dates=['date'])
    p = p.loc[p.date.dt.year.between(2003, last)]
    return p.set_index(['Symbol', 'date']).sort_index()


def market(frame):
    """Arrays for one market. A day is usable if it is a regular session with positive finite rv5, bv and rsv
    (rsv < rv5 so that the upside semivariance is positive). Origins t: the W sessions ending at t and the
    H_MAX sessions after t are all usable, so both horizons share the same origins."""
    x = frame[['rv5', 'bv', 'rsv']].to_numpy(float)
    ok = (frame.regular_session.astype(bool).to_numpy() & np.isfinite(x).all(1) & (x > 0).all(1)
          & (x[:, 2] < x[:, 0]))
    x = np.where(ok[:, None], x, np.nan)
    span = sliding_window_view(ok, W + H_MAX).all(1)
    origins = np.flatnonzero(span) + W - 1
    rv = x[:, 0]
    targets = {h: np.array([rv[t + 1:t + h + 1].mean() for t in origins]) for h in HORIZONS}
    return dict(rv=rv, bv=x[:, 1], rsv=x[:, 2], origins=origins,
                dates=frame.index.get_level_values('date')[origins], targets=targets)


def schedule(mkt, mode, h):
    """Refit blocks: list of (fit, score) index arrays into the origins. Scored origins lie in the scoring years
    (holdout: target days too); a block's fit uses origins whose whole target is realised by the block's first
    origin (origin + h <= first scored origin, in sessions)."""
    o, years = mkt['origins'], mkt['dates'].year
    lo, hi = DEV_SCORE if mode == 'dev' else HOLDOUT_SCORE
    score = np.flatnonzero((years >= lo) & (years <= hi))
    blocks = []
    for i in range(0, len(score), REFIT_EVERY):
        s = score[i:i + REFIT_EVERY]
        fit = np.flatnonzero(o + h <= o[s[0]])
        blocks.append((fit, s))
    return blocks
