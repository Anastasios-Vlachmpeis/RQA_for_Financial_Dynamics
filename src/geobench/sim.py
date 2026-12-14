"""Phase A simulation: the E3 two-regime Markov stochastic-volatility law (same as
condpred.systems.ms_sv_intraday, with vectorised draws), plus jump and noise contamination."""
import numpy as np

BARS = 78
P = np.array([[0.99, 0.01], [0.03, 0.97]])

CONDITIONS = [
    dict(name='clean', factor='clean', level=0.0),
    *(dict(name=f'jumps {lam:g}/day', factor='jumps', level=lam, jump=(lam, 5.0)) for lam in (0.05, 0.2, 0.5)),
    *(dict(name=f'noise {w * 100:g}%', factor='noise', level=w, noise=w) for w in (0.0001, 0.0002, 0.0005, 0.001)),
    dict(name='jumps 0.2 + noise 0.05%', factor='combined', level=1.0, jump=(0.2, 5.0), noise=0.0005),
]


def simulate(n_days, seed, calm=0.008, stress=0.02, logvol_phi=0.9, logvol_sd=0.15, burn=50):
    """Intraday returns (n_days, BARS) and the true daily regime (0 calm, 1 stressed)."""
    rng = np.random.default_rng(seed)
    n = burn + n_days
    reg = np.zeros(n, dtype=int)
    switch = rng.random(n)
    shocks = rng.standard_normal(n)
    log_h = np.zeros(n)
    for d in range(1, n):
        reg[d] = 1 - reg[d - 1] if switch[d] > P[reg[d - 1], reg[d - 1]] else reg[d - 1]
        log_h[d] = logvol_phi * log_h[d - 1] + logvol_sd * shocks[d]
    vol = np.where(reg == 0, calm, stress) * np.exp(log_h)
    r = vol[:, None] / np.sqrt(BARS) * rng.standard_normal((n, BARS))
    return r[burn:], reg[burn:]


def simulate_shape(n_days, seed, base=0.012, phis=(0.5, 0.98), sd=0.5, burn=50):
    """Two regimes that differ only in volatility *dynamics*: log-volatility is AR(1) with persistence
    0.5 (regime 0, choppy) or 0.98 (regime 1, clustered), innovations scaled so both regimes have the same
    stationary mean and spread of log-volatility. The level alone does not reveal the regime; its
    recurrence structure should. Same Markov switching probabilities as `simulate`."""
    rng = np.random.default_rng(seed)
    n = burn + n_days
    phis = np.asarray(phis, float)
    sds = sd * np.sqrt(1 - phis ** 2)
    reg = np.zeros(n, dtype=int)
    switch = rng.random(n)
    shocks = rng.standard_normal(n)
    log_h = np.zeros(n)
    for d in range(1, n):
        reg[d] = 1 - reg[d - 1] if switch[d] > P[reg[d - 1], reg[d - 1]] else reg[d - 1]
        log_h[d] = phis[reg[d]] * log_h[d - 1] + sds[reg[d]] * shocks[d]
    vol = base * np.exp(log_h)
    r = vol[:, None] / np.sqrt(BARS) * rng.standard_normal((n, BARS))
    return r[burn:], reg[burn:]


def observe(r, cond, seed):
    """Observed intraday returns under a condition; the clean path is never modified."""
    rng = np.random.default_rng([seed, 7919, len(cond['name'])] + [ord(c) for c in cond['name']])
    r = r.copy()
    if cond.get('jump'):
        lam, k = cond['jump']
        sd_bar = np.sqrt(np.mean(r ** 2))
        flat = r.ravel()
        n_jumps = rng.poisson(lam * len(r))
        np.add.at(flat, rng.integers(0, flat.size, n_jumps), rng.normal(0, k * sd_bar, n_jumps))
        r = flat.reshape(r.shape)
    if cond.get('noise'):
        p = np.concatenate([[0.0], np.cumsum(r.ravel())]) + rng.normal(0, cond['noise'], r.size + 1)
        r = np.diff(p).reshape(r.shape)
    return r


def daily_rv(r):
    return (r ** 2).sum(1)


def labels(reg, ends, horizon=5):
    """A1 nowcast: stressed today. A2 onset: calm today and stressed within the next `horizon` days."""
    ends = np.asarray(ends)
    nowcast = reg[ends]
    ahead = np.stack([reg[ends + h] for h in range(1, horizon + 1)]).max(0)
    onset = np.where(reg[ends] == 0, ahead, -1)          # -1 marks days outside the onset task
    return nowcast, onset
