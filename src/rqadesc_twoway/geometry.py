"""rqadesc.geometry with the β-divergence kept in both directions: D[i, j] = d_β(state i | state j).
Same dissimilarities, rules, levels and measures. For a matrix that is not symmetric, the cutoffs of the first two
rules use both halves of the plot. FAN keeps, in each column j, the k rows i with the smallest d(state i | state j)."""
import numpy as np

from geobench_twoway.arms import beta_batch, cells
from rqadesc import geometry as averaged
from rqadesc.geometry import (BETAS, DISS, DISS_BETA, KS, M, METRICS, REDUCED_DISS, REDUCED_KS, TAU, W,  # noqa: F401
                              levels, states)
from rqadesc_twoway import kernel

RULES = ('fixed threshold', 'fixed recurrence rate', 'FAN', 'mutual FAN')


def dissimilarity(s, d):
    return averaged.dissimilarity(s, d) if d in (0, 1) else beta_batch(s, DISS_BETA[d])


def calibrate(s, diss=range(len(DISS)), ks=KS):
    """Fixed-threshold ε per dissimilarity and level: pooled quantile over the calibration windows."""
    rr, _ = levels(s.shape[1], ks)
    return np.array([np.quantile(cells(dissimilarity(s, d)).ravel(), rr) for d in diss])


def plots(D, eps_fixed, ks=KS):
    """Yield (rule index, level index, plot). Main diagonal is never recurrent."""
    n = D.shape[1]
    _, q = levels(n, ks)                                        # recurrent pairs; twice as many cells in both halves
    c = cells(D)
    q = q * (c.shape[1] // (n * (n - 1) // 2))
    srt = np.sort(c, axis=1)
    Dm = D.copy()
    Dm[:, np.eye(n, dtype=bool)] = np.inf
    order = np.argsort(Dm, axis=1, kind='stable')
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(n)[None, :, None], axis=1)      # rank of each row within its column
    for li, k in enumerate(ks):
        yield 0, li, Dm <= eps_fixed[li]
        yield 1, li, Dm <= srt[:, q[li] - 1][:, None, None]
        F = rank < k
        yield 2, li, F
        yield 3, li, F & F.transpose(0, 2, 1)


def compute(s, eps_fixed, diss=range(len(DISS)), ks=KS):
    """(B, len(diss), 4, len(ks), 14) float32: METRICS, then K2 and whether it could be estimated.
    The anchors (0 and 1) must come first in `diss`."""
    diss = list(diss)
    assert diss[:2] == [0, 1]
    out = np.empty((len(s), len(diss), len(RULES), len(ks), len(METRICS) + 2), np.float32)
    anchors = {(d, ri, li): R for d in (0, 1) for ri, li, R in plots(dissimilarity(s, d), eps_fixed[d], ks)}
    for di, d in enumerate(diss):
        gen = ((ri, li, anchors[d, ri, li]) for ri in range(len(RULES)) for li in range(len(ks))) if d in (0, 1) \
            else plots(dissimilarity(s, d), eps_fixed[di], ks)
        for ri, li, R in gen:
            out[:, di, ri, li] = kernel.measures(R, anchors[0, ri, li], anchors[1, ri, li])
    return out
