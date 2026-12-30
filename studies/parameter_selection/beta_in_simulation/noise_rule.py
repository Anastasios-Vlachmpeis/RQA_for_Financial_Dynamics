"""Noise rule: beta from the series alone.

Noise is the part of a day that does not carry over to the days around it. If its variance grows as
level**(2 - beta), a line of log variance on log level gives beta. One beta serves both plot versions.
It should decline when carry_over < 0.85, the standard error is above 0.5, or the estimate is missing."""

import json, numpy as np
from simulation import HERE, hidden_states, level_value, add_noise

P = json.load(open(HERE / "large_volatility_moves.json"))
T = 1000
SD = 0.25


def drifting_series(rng, n, a, sd):
    """Log volatility that drifts a little every day (a = persistence, sd = size)."""
    e = rng.normal(size=(n, T)) * sd * np.sqrt(1 - a * a)
    z = np.empty((n, T))
    z[:, 0] = rng.normal(size=n) * sd
    for t in range(1, T):
        z[:, t] = a * z[:, t - 1] + e[:, t]
    return z


def simulated_series(rng, w, dyn, n=8):
    """n observed series of 1000 days. dyn: step, iid, a persistence, or (slow, fast, share of fast)."""
    if dyn == "step":
        mu = level_value(hidden_states(rng, n, T, 17, "three"), 17)
    elif dyn == "iid":
        mu = level_value(rng.integers(0, 17, (n, T)), 17)
    else:
        if isinstance(dyn, float):
            z = drifting_series(rng, n, dyn, SD)
        else:
            s, f, share = dyn
            z = drifting_series(rng, n, s, SD * np.sqrt(1 - share)) + drifting_series(
                rng, n, f, SD * np.sqrt(share)
            )
        z = np.abs((z + 0.5 + 1) % 2 - 1)
        mu = 10**z
    phi = P["phi"][w]
    x = add_noise(rng, w, mu, phi).astype(float)
    while (x <= 0).any():
        b = x <= 0
        x[b] = add_noise(rng, w, mu[b], phi)
    return x


def first_noise_rule(x):
    """The earlier version. Counts daily volatility changes as noise."""
    m = (x[:, :-3] + x[:, 1:-2] + x[:, 2:-1] + x[:, 3:]).ravel() / 4
    d = ((x[:, 2:-1] - x[:, 1:-2]) ** 2).ravel()
    b = np.array_split(np.argsort(m), 20)
    return (
        2
        - np.polyfit([np.log(np.median(m[k])) for k in b], [np.log(np.median(d[k]) + 1e-300) for k in b], 1)[
            0
        ]
    )


def fit(side, c, v, nb):
    """beta = 2 - slope of log noise variance on log level, over equal-count bins."""
    b = np.array_split(np.argsort(side), nb)
    X = np.array([c[k].mean() for k in b])
    V = np.array([v[k].mean() for k in b])
    ok = V > 0
    if ok.sum() < 0.75 * nb or ok.sum() < 3:
        return (np.nan, X)
    return (2 - np.polyfit(np.log(X[ok]), np.log(V[ok]), 1)[0], X)


def estimate_beta(x, nb=8, B=100, seed=0):
    """Returns beta, its standard error (50-day block bootstrap), level range, share of failed resamples."""
    s, c, v = noise_parts(x)
    n, L = s.shape
    est, X = fit(s.ravel(), c.ravel(), v.ravel(), nb)
    q = L // 50
    rng = np.random.default_rng(seed)
    bs = []
    S, C, V = [a[:, : q * 50].reshape(n * q, 50) for a in (s, c, v)]
    for _ in range(B):
        i = rng.integers(0, n * q, n * q)
        bs.append(fit(S[i].ravel(), C[i].ravel(), V[i].ravel(), nb)[0])
    return (est, np.nanstd(bs), X[-1] / X[0], np.isnan(bs).mean())


def noise_parts(x):
    """Level from days 3 and 4 away; noise from days 1 and 2 away, with the drift part subtracted."""
    p = 5
    g = lambda k: x[:, p + k : x.shape[1] - p + k]
    c = g(0)
    V = lambda h: -(g(h) - c) * (c - g(-h))
    return (np.exp(sum((np.log(g(k)) for k in (-4, -3, 3, 4))) / 4), c, V(1) - (V(2) - V(1)) / 3)


def carry_over(x, nb=8):
    """How much of a level difference in nearby days is still there on the day itself (0 none, 1 all)."""
    s, c, _ = noise_parts(x)
    s, c = (s.ravel(), c.ravel())
    b = np.array_split(np.argsort(s), nb)
    return np.polyfit([np.log(s[k]).mean() for k in b], [np.log(c[k].mean()) for k in b], 1)[0]
