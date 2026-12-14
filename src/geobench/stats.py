"""Losses and paired tests."""
import numpy as np
from scipy import stats

EPS = 1e-6


def log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(y, p):
    y = np.asarray(y).astype(bool)
    if y.all() or not y.any():
        return np.nan
    r = stats.rankdata(p)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def dm_test(diff, lags=5):
    """Diebold–Mariano on a loss difference series (Newey–West variance). Returns (stat, two-sided p)."""
    diff = np.asarray(diff, float)
    n, c = len(diff), diff - diff.mean()
    var = c @ c / n + 2 * sum((1 - k / (lags + 1)) * (c[k:] @ c[:-k]) / n for k in range(1, lags + 1))
    if var <= 0:
        return 0.0, 1.0
    stat = diff.mean() / np.sqrt(var / n)
    return stat, 2 * stats.norm.sf(abs(stat))


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def bootstrap_mean_ci(values, n_boot=10000, seed=1):
    """95% interval for the mean, resampling the units (rows)."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    draws = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    return np.quantile(draws, 0.025), np.quantile(draws, 0.975)


def mcs(losses, alpha=0.10, n_boot=2000, block=10, seed=0):
    """Model Confidence Set (Hansen, Lunde & Nason 2011), T_max statistic, moving-block bootstrap.
    losses: (T, K) daily losses. Returns a boolean mask of models in the set."""
    L = np.asarray(losses, float)
    T, K = L.shape
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    c = np.vstack([np.zeros(K), np.cumsum(L, 0)])
    block_means = (c[block:] - c[:-block]) / block                     # mean of each block start, (T-block+1, K)
    starts = rng.integers(0, T - block + 1, size=(n_boot, n_blocks))
    boot_all = np.concatenate([block_means[s].mean(1) for s in np.array_split(starts, 20)])   # (n_boot, K)
    keep = np.ones(K, bool)
    while keep.sum() > 1:
        S, boot = L[:, keep], boot_all[:, keep]
        dbar = S.mean(0) - S.mean()                       # loss of each model relative to the average
        bdev = boot - boot.mean(1, keepdims=True) - dbar
        se = np.sqrt((bdev ** 2).mean(0))
        t = dbar / np.where(se > 0, se, np.inf)
        tmax_boot = (bdev / np.where(se > 0, se, np.inf)).max(1)
        if (tmax_boot >= t.max()).mean() >= alpha:
            break
        keep[np.flatnonzero(keep)[np.argmax(t)]] = False
    return keep
