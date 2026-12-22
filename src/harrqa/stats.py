"""Paired tests: Diebold-Mariano with the Harvey-Leybourne-Newbold correction, Holm, bootstrap over markets.
The Model Confidence Set is geobench.stats.mcs (Hansen, Lunde & Nason 2011, T_max, moving-block bootstrap)."""
import numpy as np
from scipy import stats

from geobench.stats import holm, mcs  # noqa: F401  (re-exported)


def nw_lags(h):
    return 5 if h == 1 else 2 * h


def dm_hln(diff, h):
    """diff = loss(A) - loss(B), daily. Newey-West variance (Bartlett, nw_lags(h)), HLN small-sample factor,
    Student t with n-1 df. Negative stat: A has lower loss. Returns (stat, two-sided p)."""
    d = np.asarray(diff, float)
    n, c = len(d), d - d.mean()
    L = nw_lags(h)
    var = c @ c / n + 2 * sum((1 - k / (L + 1)) * (c[k:] @ c[:-k]) / n for k in range(1, L + 1))
    if var <= 0:
        return 0.0, 1.0
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), n - 1)


def boot_ci(values, n_boot=10000, seed=1):
    v = np.asarray(values, float)
    draws = v[np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))].mean(1)
    return np.quantile(draws, 0.025), np.quantile(draws, 0.975)
