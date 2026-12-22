"""Regressors known at the close of each origin t: HAR, HAR-CJ and SHAR terms (as in step 1b, HAR_RQA.ipynb),
plain statistics of the 63-day window, and RQA measures of the window's recurrence plot."""
import numpy as np

from geobench import rqa as grqa
from rqadesc import geometry as g
from harrqa.data import W

M, TAU = g.M, g.TAU
RQA_NAMES = ['RR', *grqa.MEASURES, 'ASYM']       # RR, DET, L, Lmax, ENTR, LAM, TT, LAM_h, TT_h, ASYM
STAT_NAMES = ['sd', 'max-median', 'acf1']        # of log rv5 over the window (the plain-statistics control)


def lagged_mean(v, t, k):
    return np.mean([v[t - j] for j in range(k)], axis=0)       # v[t], ..., v[t-k+1]: known at the close of t


def baselines(mkt):
    """Design matrices (with intercept) for HAR, HAR-CJ and SHAR, one row per origin."""
    rv, bv, down, t = mkt['rv'], mkt['bv'], mkt['rsv'], mkt['origins']
    c = np.minimum(rv, bv)
    jump = np.log1p((rv - c) / c)
    lrv, lc = np.log(rv), np.log(c)
    one = np.ones(len(t))
    return {
        'HAR': np.column_stack([one, *(lagged_mean(lrv, t, k) for k in (1, 5, 22))]),
        'HAR-CJ': np.column_stack([one, *(lagged_mean(lc, t, k) for k in (1, 5, 22)),
                                   lagged_mean(jump, t, 1), lagged_mean(jump, t, 5)]),
        'SHAR': np.column_stack([one, np.log(down[t]), np.log(rv - down)[t],
                                 lagged_mean(lrv, t, 5), lagged_mean(lrv, t, 22)]),
    }


def windows(mkt):
    """(origins, W) array of rv5 over the window ending at each origin, oldest first."""
    t = mkt['origins']
    return mkt['rv'][t[:, None] - W + 1 + np.arange(W)[None, :]]


def window_stats(win):
    lw = np.log(win)
    c = lw - lw.mean(1, keepdims=True)
    acf1 = (c[:, 1:] * c[:, :-1]).sum(1) / (c ** 2).sum(1)
    return np.column_stack([lw.std(1), lw.max(1) - np.median(lw, 1), acf1])


def shuffle_within(win, seed):
    """Each window's days in a random order (one permutation per origin): same values, no time order."""
    rng = np.random.default_rng(seed)
    return np.take_along_axis(win, rng.random(win.shape).argsort(1), 1)


def states(win):
    n = W - (M - 1) * TAU
    idx = np.arange(n)[:, None] + TAU * np.arange(M)[None, :]
    return win[:, idx]                                          # (B, n, M)


def distances(win, diss):
    return g.dissimilarity(states(win), g.DISS.index(diss))


def calibrate_eps(win, diss, k):
    """Fixed-radius ε: pooled quantile of all off-diagonal distances of the calibration windows at rate k/(n-1)."""
    n = W - (M - 1) * TAU
    return float(np.quantile(g.offdiag(distances(win, diss)).ravel(), k / (n - 1)))


def plot(D, rule, k, eps=None):
    """Binary plots, main diagonal never recurrent, with the rqadesc rule definitions."""
    B, n, _ = D.shape
    Dm = D.copy()
    Dm[:, np.eye(n, dtype=bool)] = np.inf
    if rule == 'fixed radius':
        return Dm <= eps
    if rule == 'fixed density':
        q = int(np.clip(round(k * n / 2), 1, n * (n - 1) // 2))
        return Dm <= np.sort(g.offdiag(D), 1)[:, q - 1][:, None, None]
    rank = np.argsort(np.argsort(Dm, axis=1, kind='stable'), axis=1, kind='stable')
    F = rank < k
    if rule == 'FAN':
        return F
    if rule == 'mutual FAN':
        return F & F.transpose(0, 2, 1)
    raise ValueError(rule)


def measures(R):
    """RQA_NAMES for a batch of plots."""
    B, n, _ = R.shape
    tot = R.sum((1, 2))
    asym = np.divide((R & ~R.transpose(0, 2, 1)).sum((1, 2)), tot, out=np.zeros(B), where=tot > 0)
    return np.column_stack([tot / (n * (n - 1)), grqa.rqa_batch(R), asym])


def rqa_features(win, setting, eps=None, batch=1000):
    """All RQA_NAMES for one plot setting {'diss','rule','k'} over every window."""
    out = []
    for i in range(0, len(win), batch):
        out.append(measures(plot(distances(win[i:i + batch], setting['diss']), setting['rule'], setting['k'], eps)))
    return np.concatenate(out)
