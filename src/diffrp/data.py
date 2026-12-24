"""Panel loading, rolling windows, HAR log-forecasts, and purge-safe expanding folds."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

SYMBOLS = '.AEX .BFX .FCHI .FTSE .GDAXI .IBEX .OSEAX .SSMI'.split()
DEV_FOLD_YEARS = (2009, 2011, 2013)   # 2-year blocks covering 2009-2014 in train.csv


def load_panel(data_dir, mode: str = 'dev') -> pd.DataFrame:
    """mode 'dev': train.csv (2003-2014). mode 'holdout': panel_2003_2019.csv (2003-2019)."""
    name, last = ('train.csv', 2014) if mode == 'dev' else ('panel_2003_2019.csv', 2019)
    p = pd.read_csv(data_dir / name, usecols=['Symbol', 'date', 'regular_session', 'rv5'], parse_dates=['date'])
    p = p.loc[p.date.dt.year.between(2003, last)]
    return p.set_index(['Symbol', 'date']).sort_index()


def market_windows(frame: pd.DataFrame, window: int = 126, horizon: int = 1) -> dict:
    """Strict usable windows of length `window` ending at origin t, targeting mean rv5 over [t+1..t+h]."""
    rv = frame['rv5'].to_numpy(float)
    ok = frame['regular_session'].astype(bool).to_numpy() & np.isfinite(rv) & (rv > 0)
    rv = np.where(ok, rv, np.nan)
    span = sliding_window_view(ok, window + horizon).all(1)
    origins = np.flatnonzero(span) + window - 1
    win = rv[origins[:, None] - window + 1 + np.arange(window)[None, :]]
    y = np.array([rv[t + 1:t + horizon + 1].mean() for t in origins], dtype=float)
    dates = frame.index.get_level_values('date')[origins]

    lrv = np.log(rv)
    har_x = np.column_stack([
        np.ones(len(origins)),
        *(np.mean([lrv[origins - j] for j in range(k)], axis=0) for k in (1, 5, 22)),
    ])
    return dict(win=win, y=y, har_x=har_x, origins=origins, dates=dates, window=window, horizon=horizon)


def expanding_folds(mkt: dict, mode: str = 'dev', purge_windows: bool = True) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Leakage-free expanding folds.

    When purge_windows=True, excludes every fit origin whose rolling window or target overlaps
    any scored origin's window or target: fit_origin + max(W, h) <= first_score_origin.
    """
    o, years = mkt['origins'], mkt['dates'].year
    gap = max(mkt['window'], mkt['horizon']) if purge_windows else mkt['horizon']
    folds = []
    if mode == 'dev':
        for yr in DEV_FOLD_YEARS:
            score = np.flatnonzero((years >= yr) & (years < yr + 2))
            if not score.size:
                continue
            fit = np.flatnonzero(o + gap <= o[score[0]])
            if fit.size:
                folds.append((f'{yr}-{yr + 1}', fit, score))
    else:
        score = np.flatnonzero((years >= 2015) & (years <= 2019))
        if score.size:
            fit = np.flatnonzero(o + gap <= o[score[0]])
            if fit.size:
                folds.append(('2015-2019', fit, score))
    return folds


def fit_har_log_pred(har_x: np.ndarray, y: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Log-HAR OLS fitted strictly on `fit`, with training log-normal smearing + s²/2."""
    ly = np.log(y)
    coef = np.linalg.lstsq(har_x[fit], ly[fit], rcond=None)[0]
    s2 = float((ly[fit] - har_x[fit] @ coef).var())
    return har_x @ coef + 0.5 * s2
