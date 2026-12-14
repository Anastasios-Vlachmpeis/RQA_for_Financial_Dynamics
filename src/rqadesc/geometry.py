"""Plot settings of the descriptive study: dissimilarity × threshold rule × threshold level, and the
measures taken from each plot. One distance matrix per window and dissimilarity; every rule and level is
derived from it."""
import numpy as np

from geobench import arms, rqa

M, TAU, W = 4, 1, 63
BETAS = np.round(np.arange(-12, 37) / 6, 6)          # -2 .. 6 in steps of 1/6: 49 values, 0, 1 and 2 exact
DISS = ['Euclidean (raw)', 'Euclidean (log)'] + [f'β = {b:.4g}' for b in BETAS]
DISS_BETA = np.r_[np.nan, np.nan, BETAS]              # β value of each dissimilarity (anchors: nan)
RULES = ('fixed radius', 'fixed density', 'FAN', 'mutual FAN')
KS = (1, 2, 3, 4, 6, 9, 12, 18)                       # neighbours per state; level = k / (n - 1)
METRICS = ['RR', *rqa.MEASURES, 'ASYM', 'J_raw', 'J_log']
REDUCED_DISS = [0, 1] + [2 + i for i in range(0, len(BETAS), 4)]   # anchors + 13 β (-2, -1.33, ..., 6)
REDUCED_KS = (3, 6, 12)


def levels(n, ks=KS):
    """Recurrence rates k/(n-1) and the matching number of recurrent pairs for fixed density."""
    ks = np.asarray(ks)
    npairs = n * (n - 1) // 2
    return ks / (n - 1), np.round(ks * n / 2).astype(int).clip(1, npairs)


def states(x, ends, m=M, tau=TAU, w=W):
    return arms.embed_windows(x, ends, m=m, tau=tau, w=w)


def dissimilarity(s, d):
    """Distance matrices (B, n, n) for dissimilarity index d. States must be positive."""
    name = DISS[d]
    if d in (0, 1):
        z = s if d == 0 else np.log(s)
        diff = z[:, :, None] - z[:, None]
        return np.sqrt((diff ** 2).sum(-1))
    beta = DISS_BETA[d]
    f = np.log(s) if beta == 1 else s ** (beta - 1) / (beta - 1)
    return 0.5 * np.einsum('bijk,bijk->bij', s[:, :, None] - s[:, None], f[:, :, None] - f[:, None])


def offdiag(D):
    iu = np.triu_indices(D.shape[1], 1)
    return D[:, iu[0], iu[1]]


def calibrate(s, diss=range(len(DISS)), ks=KS):
    """Fixed-radius ε per dissimilarity and level: the pooled quantile of all off-diagonal distances of the
    calibration windows, so that the average recurrence rate equals the level."""
    n = s.shape[1]
    rr, _ = levels(n, ks)
    return np.array([np.quantile(offdiag(dissimilarity(s, d)).ravel(), rr) for d in diss])


def plots(D, eps_fixed, ks=KS):
    """Yield (rule index, level index, plot) for one distance batch. Main diagonal is never recurrent."""
    B, n, _ = D.shape
    eye = np.eye(n, dtype=bool)
    rr, q = levels(n, ks)
    srt = np.sort(offdiag(D), axis=1)
    Dm = D.copy()
    Dm[:, eye] = np.inf
    rank = np.argsort(np.argsort(Dm, axis=1, kind='stable'), axis=1, kind='stable')   # rank of row within column
    for li, k in enumerate(ks):
        R = Dm <= eps_fixed[li]
        yield 0, li, R
        R = Dm <= srt[:, q[li] - 1][:, None, None]
        yield 1, li, R
        F = rank < k
        yield 2, li, F
        yield 3, li, F & F.transpose(0, 2, 1)


def plot_measures(R, R_raw, R_log):
    """METRICS for a batch of plots, shape (B, 12)."""
    B, n, _ = R.shape
    tot = R.sum((1, 2))
    rr = tot / (n * (n - 1))
    asym = np.divide((R & ~R.transpose(0, 2, 1)).sum((1, 2)), tot, out=np.zeros(B), where=tot > 0)
    def jac(A):
        union = (R | A).sum((1, 2))
        return np.divide((R & A).sum((1, 2)), union, out=np.ones(B), where=union > 0)
    return np.column_stack([rr, rqa.rqa_batch(R), asym, jac(R_raw), jac(R_log)])


def compute(s, eps_fixed, diss=range(len(DISS)), ks=KS):
    """All settings for a batch of states: array (B, len(diss), 4, len(ks), 12), float32.
    eps_fixed has one row per entry of `diss`. The anchors (0 and 1) must come first in `diss`."""
    diss = list(diss)
    assert diss[:2] == [0, 1]
    out = np.empty((len(s), len(diss), len(RULES), len(ks), len(METRICS)), np.float32)
    anchors = {(d, ri, li): R for d in (0, 1) for ri, li, R in plots(dissimilarity(s, d), eps_fixed[d], ks)}
    for di, d in enumerate(diss):
        gen = ((ri, li, anchors[d, ri, li]) for ri in range(len(RULES)) for li in range(len(ks))) if d in (0, 1) \
            else plots(dissimilarity(s, d), eps_fixed[di], ks)
        for ri, li, R in gen:
            out[:, di, ri, li] = plot_measures(R, anchors[0, ri, li], anchors[1, ri, li])
    return out
