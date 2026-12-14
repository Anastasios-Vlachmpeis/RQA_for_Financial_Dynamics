"""Data for the descriptive study: simulated regimes that differ in one thing only, switch paths, and the
real training panel (8 European indices, 2003-2014)."""
import numpy as np
import pandas as pd

from geobench import sim

BARS = sim.BARS
GENERATORS = ('level', 'persistence', 'jumps')
JUMP = (0.2, 5.0)                     # regime 1 of the jump generator: 0.2 jumps/day, size 5 sd of a bar
SERIES, PER_SERIES, STRIDE = 20, 100, 10
W = 63


def params(gen, regime):
    """(log-vol persistence φ, innovation sd, base volatility, jumps on) for one generator and regime."""
    if gen == 'level':                # E3 law: calm 0.008 vs stressed 0.02, same dynamics
        return 0.9, 0.15, (0.008, 0.02)[regime], False
    if gen == 'persistence':          # same stationary level and spread, persistence 0.5 vs 0.98
        phi = (0.5, 0.98)[regime]
        return phi, 0.5 * np.sqrt(1 - phi ** 2), 0.012, False
    if gen == 'jumps':                # E3 calm law in both regimes, jumps only in regime 1
        return 0.9, 0.15, 0.008, regime == 1
    raise ValueError(gen)


def path(gen, reg, seed):
    """Intraday returns (days, BARS) for a regime sequence `reg`; log-volatility is continuous across switches."""
    rng = np.random.default_rng(seed)
    reg = np.asarray(reg)
    p = [params(gen, r) for r in (0, 1)]
    phi = np.array([p[r][0] for r in reg]); sd = np.array([p[r][1] for r in reg])
    base = np.array([p[r][2] for r in reg]); jumps = np.array([p[r][3] for r in reg])
    shocks = rng.standard_normal(len(reg))
    log_h = np.empty(len(reg))
    log_h[0] = shocks[0] * sd[0] / np.sqrt(1 - phi[0] ** 2)          # start in the stationary law
    for d in range(1, len(reg)):
        log_h[d] = phi[d] * log_h[d - 1] + sd[d] * shocks[d]
    r = (base * np.exp(log_h))[:, None] / np.sqrt(BARS) * rng.standard_normal((len(reg), BARS))
    if jumps.any():
        lam, k = JUMP
        sd_bar = np.sqrt(np.mean(r ** 2))
        days = np.flatnonzero(jumps)
        n_j = rng.poisson(lam, len(days))
        d_idx = np.repeat(days, n_j)
        r[d_idx, rng.integers(0, BARS, len(d_idx))] += rng.normal(0, k * sd_bar, len(d_idx))
    return r


def pure_windows(gen, cond=None, series=SERIES):
    """Part 1 / Part 3: per regime, `series` single-regime paths, 100 windows each (stride 10). Path s of regime 1
    is path s of regime 0 with only the generator's parameter changed (same random numbers).
    Returns daily rv per path and a meta frame (one row per window)."""
    n_days = W + (PER_SERIES - 1) * STRIDE
    xs, rows = [], []
    for regime in (0, 1):
        for s in range(series):
            # common random numbers: path s uses the same shocks in both regimes, so the two regimes differ
            # only in the one parameter the generator changes (and the contamination is the same too)
            seed = [GENERATORS.index(gen), s]
            r = path(gen, np.full(n_days, regime), seed)
            if cond is not None:
                r = sim.observe(r, cond, seed=s)
            xs.append(sim.daily_rv(r))
            for j in range(PER_SERIES):
                rows.append(dict(path=len(xs) - 1, end=W - 1 + j * STRIDE, regime=regime, cluster=s))
    return xs, pd.DataFrame(rows)


SWITCHES, BEFORE, AFTER = 200, 200, 70
OFFSETS = np.arange(-12, 64, 3)


def switch_windows(gen):
    """Part 2: paths in regime 0 for BEFORE days, then regime 1; windows end OFFSETS days after the switch."""
    xs, rows = [], []
    reg = np.r_[np.zeros(BEFORE, int), np.ones(AFTER, int)]
    for s in range(SWITCHES):
        xs.append(sim.daily_rv(path(gen, reg, [GENERATORS.index(gen), 7, s])))
        for off in OFFSETS:
            rows.append(dict(path=s, end=BEFORE + off, offset=off, cluster=s))
    return xs, pd.DataFrame(rows)


SYMBOLS = ['.AEX', '.BFX', '.FCHI', '.FTSE', '.GDAXI', '.IBEX', '.OSEAX', '.SSMI']
EPISODES = {'2008–09 crisis': ('2008-09-01', '2009-06-30'), '2011–12 euro crisis': ('2011-07-01', '2012-06-30'),
            'calm 2005–06': ('2005-01-01', '2006-12-31'), 'calm 2013–14': ('2013-01-01', '2014-12-31')}


def real_windows(root, symbol, w=W):
    """Part 5: every window of `w` regular sessions with positive rv5 and bv, in train.csv (2003-2014).
    Returns daily rv5 and a meta frame with regime labels, HAR terms and the date of each window end."""
    panel = pd.read_csv(root / 'data/processed/european_indices/train.csv',
                        usecols=['Symbol', 'date', 'regular_session', 'rv5', 'bv'], parse_dates=['date'])
    f = panel[panel.Symbol == symbol].sort_values('date').reset_index(drop=True)
    ok = f.regular_session.astype(bool) & (f.rv5 > 0) & (f.bv > 0) & np.isfinite(f.rv5) & np.isfinite(f.bv)
    rv = f.rv5.where(ok).to_numpy()
    lrv = np.log(rv)
    good = np.convolve(ok.to_numpy().astype(int), np.ones(w, int), 'valid') == w
    ends = np.flatnonzero(good) + w - 1
    level = pd.Series(lrv).rolling(22).mean().to_numpy()
    high_cut = np.nanquantile(level[ok.to_numpy()], 0.75)
    jshare = (f.rv5 - np.minimum(f.rv5, f.bv)).where(ok).to_numpy()
    win_jump = np.array([np.nansum(jshare[t - w + 1:t + 1]) / np.nansum(rv[t - w + 1:t + 1]) for t in ends])
    meta = pd.DataFrame(dict(path=0, end=ends, date=f.date.to_numpy()[ends], symbol=symbol,
                             level22=level[ends], high=(level[ends] > high_cut).astype(int),
                             jump_share=win_jump,
                             har1=lrv[ends], har5=[np.mean(lrv[t - 4:t + 1]) for t in ends],
                             har22=level[ends]))
    meta['jump_heavy'] = (meta.jump_share > meta.jump_share.quantile(0.9)).astype(int)
    meta['episode'] = ''
    for name, (a, b) in EPISODES.items():
        meta.loc[meta.date.between(a, b), 'episode'] = name
    meta['cluster'] = symbol + ':' + (meta.end // w).astype(str)
    # onsets: the 22-day level crosses above the cut, after at least 20 sessions below it
    above = np.nan_to_num(level > high_cut).astype(bool)
    onsets = [t for t in range(21, len(level)) if above[t] and not above[t - 20:t].any()]
    meta['days_from_onset'] = np.nan
    for t0 in onsets:
        near = (meta.end >= t0 - 20) & (meta.end <= t0 + 20)
        meta.loc[near, 'days_from_onset'] = meta.loc[near, 'end'] - t0
    return [rv], meta


def state_range(x, meta, m=4, w=W):
    """Mean and max, over the states of each window, of the log-range inside a state (for the FAN track)."""
    out = np.empty((len(meta), 2))
    for i, (p, t) in enumerate(zip(meta.path, meta.end)):
        lx = np.log(x[p][t - w + 1:t + 1])
        st = np.lib.stride_tricks.sliding_window_view(lx, m)
        rng = st.max(1) - st.min(1)
        out[i] = rng.mean(), rng.max()
    return out
