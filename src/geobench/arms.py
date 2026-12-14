"""Recurrence-plot arms: one dissimilarity and one threshold rule per arm. Everything else is fixed."""
import numpy as np

M, TAU, W, RR, FAN_K = 4, 1, 63, 0.10, 6
BETAS = (0.5, 1.0, 1.5, 3.0, 4.0, 5.0)
DISSIMILARITIES = ('Euclidean (raw)', 'Euclidean (log)', *(f'β = {b:g}' for b in BETAS))
THRESHOLDS = ('global', 'FAN')
ARMS = [(d, t) for d in DISSIMILARITIES for t in THRESHOLDS]
REFERENCES = [('Euclidean (raw)', 'global'), ('Euclidean (log)', 'global')]
N_STATES = W - (M - 1) * TAU


def embed_windows(x, ends, m=M, tau=TAU, w=W):
    """States of each window x[t-w+1 : t+1], shape (len(ends), w-(m-1)tau, m). Window ends at t inclusive."""
    x = np.asarray(x, float)
    n = w - (m - 1) * tau
    starts = np.asarray(ends) - w + 1
    idx = starts[:, None, None] + np.arange(n)[None, :, None] + tau * np.arange(m)[None, None, :]
    return x[idx]


def dissimilarity(states, name):
    """Batch of dissimilarity matrices, shape (B, n, n). States must be positive except for raw Euclidean."""
    if name == 'Euclidean (raw)':
        s = states
    elif name == 'Euclidean (log)':
        s = np.log(states)
    else:
        beta = float(name.split('=')[1])
        f = np.log(states) if beta == 1 else states ** (beta - 1) / (beta - 1)
        # symmetric β-divergence summed over coordinates: (x - y)(f(x) - f(y)) / 2
        return 0.5 * np.einsum('bijk,bijk->bij', states[:, :, None] - states[:, None],
                               f[:, :, None] - f[:, None])
    diff = s[:, :, None] - s[:, None]
    return np.sqrt((diff ** 2).sum(-1))


def threshold(D, rule, rr=RR, k=FAN_K):
    """Binary plots with the main diagonal False. global: ε per plot at the rr-quantile of
    off-diagonal pairs. FAN: each column keeps its k nearest other states (asymmetric)."""
    B, n, _ = D.shape
    D = D.copy()
    eye = np.eye(n, dtype=bool)
    if rule == 'global':
        iu = np.triu_indices(n, 1)
        eps = np.quantile(D[:, iu[0], iu[1]], rr, axis=1)
        R = D <= eps[:, None, None]
        R[:, eye] = False
        return R
    D[:, eye] = np.inf
    order = np.argsort(D, axis=1, kind='stable')[:, :k, :]          # k nearest rows per column
    R = np.zeros_like(D, dtype=bool)
    np.put_along_axis(R, order, True, axis=1)
    return R


def plots(x, ends, arm, batch=2000):
    """Binary recurrence plots (uint8) for one arm, window ending at each t in ends."""
    d, rule = arm
    out = np.empty((len(ends), N_STATES, N_STATES), dtype=np.uint8)
    for i in range(0, len(ends), batch):
        states = embed_windows(x, ends[i:i + batch])
        out[i:i + batch] = threshold(dissimilarity(states, d), rule)
    return out
