"""Simulated volatility, beta distances and scores shared by every script.

Each simulated market has a hidden volatility level and one kind of noise. A pair of 4-day states is "true" when all
four hidden levels match. A good beta puts true pairs closer together than other pairs.
Every score is given for symmetric plots (average of both directions) and asymmetric plots (both kept)."""

import numpy as np
from scipy.stats import rankdata
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = next((p for p in HERE.parents if (p / "pyproject.toml").is_file())) / "outputs" / "beta_in_simulation"
OUT.mkdir(parents=True, exist_ok=True)
BETA_GRID = np.arange(-1, 4.01, 0.5)
NOISE_SEED = dict(inverse_gaussian=65, gamma=66, poisson=67, gaussian=68, gamma_random_days=69)
NOISE_WORLDS = ("inverse_gaussian", "gamma", "poisson", "gaussian")
PREDICTED_BETA = dict(inverse_gaussian=-1, gamma=0, poisson=1, gaussian=2)
WINDOW_DAYS, EMBEDDING_M = (63, 4)
STATES = WINDOW_DAYS - EMBEDDING_M + 1
PAIR_I, PAIR_J = np.triu_indices(STATES, EMBEDDING_M)


def hidden_states(rng, B, T, L, mv):
    """Hidden volatility level: stays put 90% of days, otherwise moves (one step, up to three, or anywhere)."""
    s = np.empty((B, T), int)
    s[:, 0] = rng.integers(0, L, B)
    for t in range(1, T):
        go = rng.random(B) < 0.1
        c = s[:, t - 1]
        if mv == "any":
            n = (c + rng.integers(1, L, B)) % L
        else:
            k = 1 if mv == "one" else 3
            st = rng.integers(1, k + 1, B) * rng.choice([-1, 1], B)
            n = c + st
            n = np.where(n < 0, -n, n)
            n = np.where(n > L - 1, 2 * (L - 1) - n, n)
        s[:, t] = np.where(go, n, c)
    return s


def level_value(s, L):
    """Turn level 0..L-1 into a volatility between 1 and 10."""
    return 10 ** (s / (L - 1))


def add_noise(rng, w, mu, phi):
    """Observed volatility. gamma_random_days = gamma noise with a new level every day. phi = noise strength."""
    if w == "inverse_gaussian":
        return rng.wald(mu, 1 / phi)
    if w in ("gamma", "gamma_random_days"):
        return rng.gamma(1 / phi, phi * mu)
    if w == "poisson":
        return phi * rng.poisson(mu / phi)
    return rng.normal(mu, np.sqrt(phi))


def noisy_windows(rng, w, B, L, mv, phi):
    """B windows of 63 days. Windows with a value at or below zero are drawn again."""
    s = hidden_states(rng, B, WINDOW_DAYS, L, mv)
    x = add_noise(rng, w, level_value(s, L), phi).astype(float)
    bad = (x <= 0).any(1)
    r = bad.mean()
    k = 0
    while bad.any() and k < 200:
        s[bad] = hidden_states(rng, bad.sum(), WINDOW_DAYS, L, mv)
        x[bad] = add_noise(rng, w, level_value(s[bad], L), phi)
        bad = (x <= 0).any(1)
        k += 1
    return (s, x, r)


def beta_divergence(x, y, b):
    """Beta divergence d(x | y)."""
    if b == 0:
        r = x / y
        return r - np.log(r) - 1
    if b == 1:
        return x * np.log(x / y) - x + y
    return (x**b + (b - 1) * y**b - b * x * y ** (b - 1)) / (b * (b - 1))


def euclidean_transform(x, b):
    """The transform whose squared Euclidean distance matches beta locally."""
    return np.log(x) if b == 0 else x ** (b / 2)


def pair_distances(E):
    """Add day distances over the 4 days of a state. Returns both directions for every pair of states."""
    S = sum((E[:, k : k + STATES, k : k + STATES] for k in range(EMBEDDING_M)))
    return (S[:, PAIR_I, PAIR_J], S[:, PAIR_J, PAIR_I])


def auc(v, t):
    """Chance that a true pair is closer than another pair."""
    v = np.round(v / v.max(1, keepdims=True), 12)
    r = rankdata(v, axis=1)
    n1 = t.sum(1)
    n0 = t.shape[1] - n1
    return 1 - ((r * t).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def share_true_at_10_percent(v, t):
    """Share of the closest 10% of pairs that are true."""
    k = round(0.1 * v.shape[1])
    ix = np.argpartition(v, k, 1)[:, :k]
    return np.take_along_axis(t, ix, 1).mean(1)


def score_every_beta(s, x, mu=None, full=True, chunk=150):
    """Scores per window and beta: symmetric, asymmetric, and Euclidean on the transform."""
    eq = s[:, :, None] == s[:, None, :]
    T = np.ones((len(s), len(PAIR_I)), bool)
    for k in range(EMBEDDING_M):
        T &= eq[:, PAIR_I + k, PAIR_J + k]
    ok = (T.sum(1) >= 5) & ((~T).sum(1) >= 5)
    s, x, T = (s[ok], x[ok], T[ok])
    mu = None if mu is None else mu[ok]
    names = (
        ["sym", "asym"]
        + (["euc", "sym10", "asym10", "euc10"] if full else [])
        + (["clean_fwd", "clean_rev"] if mu is not None else [])
    )
    out = {n: np.empty((len(x), len(BETA_GRID))) for n in names}
    for a in range(0, len(x), chunk):
        z = slice(a, a + chunk)
        X, Y = (x[z][:, :, None], x[z][:, None, :])
        t = T[z]
        t2 = np.hstack([t, t])
        for j, b in enumerate(BETA_GRID):
            u, l = pair_distances(beta_divergence(X, Y, b))
            sy = (u + l) / 2
            as_ = np.hstack([u, l])
            out["sym"][z, j] = auc(sy, t)
            out["asym"][z, j] = auc(as_, t2)
            if full:
                e = pair_distances((euclidean_transform(X, b) - euclidean_transform(Y, b)) ** 2)[0]
                out["euc"][z, j] = auc(e, t)
                out["sym10"][z, j] = share_true_at_10_percent(sy, t)
                out["asym10"][z, j] = share_true_at_10_percent(as_, t2)
                out["euc10"][z, j] = share_true_at_10_percent(e, t)
            if mu is not None:
                C = mu[z][:, None, :]
                out["clean_fwd"][z, j] = auc(np.hstack(pair_distances(beta_divergence(X, C, b))), t2)
                out["clean_rev"][z, j] = auc(np.hstack(pair_distances(beta_divergence(C, X, b))), t2)
    return out
