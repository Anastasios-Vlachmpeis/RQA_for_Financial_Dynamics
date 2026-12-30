"""geobench.arms with the β-divergence kept in both directions: D[i, j] = d_β(state i | state j).
Only the β arms and the 10% cutoff differ from geobench.arms. The Euclidean arms are identical to it."""
import numpy as np

from geobench import arms as averaged
from geobench.arms import (ARMS, BETAS, DISSIMILARITIES, FAN_K, M, N_STATES, REFERENCES, RR, TAU,  # noqa: F401
                           THRESHOLDS, W, embed_windows)


def beta_batch(s, beta):
    """Batch version of recplay.recurrence.beta_matrix: states (B, n, m) -> divergences (B, n, n)."""
    x, y = s[:, :, None], s[:, None]
    if beta == 2:
        return 0.5 * np.einsum('bijk,bijk->bij', x - y, x - y)
    r = x / y
    if beta == 0:
        d = r - np.log(r) - 1
    elif beta == 1:
        d = y * (r * np.log(r) - r + 1)
    else:
        d = y ** beta * (r ** beta - 1 - beta * (r - 1)) / (beta * (beta - 1))
    return np.maximum(d, 0).sum(-1)                       # rounding can give about -1e-16


def cells(D):
    """Off-diagonal values that set the cutoff, (B, cells). A symmetric matrix holds every value twice, so its
    upper half is enough; otherwise both halves count."""
    iu = np.triu_indices(D.shape[1], 1)
    upper = D[:, iu[0], iu[1]]
    if np.array_equal(D, D.transpose(0, 2, 1)):
        return upper
    return np.concatenate([upper, D[:, iu[1], iu[0]]], 1)


def dissimilarity(states, name):
    if name.startswith('β'):
        return beta_batch(states, float(name.split('=')[1]))
    return averaged.dissimilarity(states, name)


def threshold(D, rule, rr=RR, k=FAN_K):
    """global: ε per plot at the rr-quantile of `cells`. FAN: each column j keeps the k rows i with the smallest
    d(state i | state j), the same column rule as geobench."""
    if rule != 'global':
        return averaged.threshold(D, rule, rr, k)
    R = D <= np.quantile(cells(D), rr, axis=1)[:, None, None]
    R[:, np.eye(D.shape[1], dtype=bool)] = False
    return R


def plots(x, ends, arm, batch=2000):
    d, rule = arm
    out = np.empty((len(ends), N_STATES, N_STATES), dtype=np.uint8)
    for i in range(0, len(ends), batch):
        out[i:i + batch] = threshold(dissimilarity(embed_windows(x, ends[i:i + batch]), d), rule)
    return out
