"""Every plot of one window: four threshold rules, for each dissimilarity, in the averaged and the two-direction version.

Rules
- fixed radius: one cutoff per index and dissimilarity, set so that the average recurrence rate has the wanted value
- fixed recurrence rate: the cutoff of each plot gives exactly the wanted recurrence rate
- FAN: each column keeps its k nearest days
- mutual FAN: the pairs that are in each other's FAN
- microstate entropy: the cutoff of each plot that makes its 2 x 2 patterns as varied as possible

Microstate entropy follows Prado et al. (2020), Chaos 30, 043123, and Corso et al. (2018), Chaos 28, 083108:
S = - sum of p ln p over the 16 possible 2 x 2 patterns, and the cutoff is the one with the largest S. They draw about
10,000 random blocks from long series. Our plots are small (60 x 60), so every block is counted and every possible cutoff
is tried. Blocks that touch the main diagonal are left out, because a day compared with itself says nothing. Blocks on
both sides of the diagonal are counted in both versions, so a symmetric plot gives the same answer in either version, and
a two-direction plot uses all it has."""
import numpy as np
from numba import njit

from geobench_twoway.arms import beta_batch
from rqadesc_twoway import kernel

MEASURES = ['RR', 'DET', 'L', 'Lmax', 'ENTR', 'LAM', 'TT', 'LAM_h', 'TT_h', 'ASYM', 'overlap with raw', 'overlap with log',
            'K2', 'K2 estimable']
VERSIONS = ('averaged', 'two-direction')
BETAS = np.arange(-4, 13) / 2                                # -2 to 6 in steps of 1/2
FEW_BETAS = np.array([-2, -1, 0, 1, 2, 3, 4, 6.])            # for surrogates and sensitivity
SHARES = np.array([3, 6, 12, 18]) / 59                       # 5%, 10%, 20% and 31% recurrence rate (k = 3, 6, 12, 18)
RULES = ('fixed radius', 'fixed recurrence rate', 'FAN', 'mutual FAN')
OWN = 'microstate entropy'

# one row per plot: (rule, setting)
PLOTS = [(r, s) for s in ('5%', '10%', '20%', '31%') for r in RULES] + [(OWN, 'own')] + \
        [(r, 'equally full') for r in RULES[:3]] + [('fixed recurrence rate', 'equally full, per β')]


def dissimilarity_names(betas=BETAS):
    return ['Euclidean (raw)', 'Euclidean (log)'] + [f'β = {b:g}' for b in betas]


def states(windows, m=4):
    """(windows, states, m): m days in a row, lag 1."""
    return np.lib.stride_tricks.sliding_window_view(windows, m, axis=1)


def distances(s, betas=BETAS):
    """{version: (windows, dissimilarities, n, n)}. Row i, column j holds d(state i | state j)."""
    def euclid(z):
        return np.sqrt(((z[:, :, None] - z[:, None]) ** 2).sum(-1))
    plain = [euclid(s), euclid(np.log(s))]
    two = [beta_batch(s, b) for b in betas]
    return {'averaged': np.stack(plain + [(D + D.transpose(0, 2, 1)) / 2 for D in two], 1),
            'two-direction': np.stack(plain + two, 1)}


@njit
def _sorted_cells(D):
    n = D.shape[0]
    v = np.empty(n * (n - 1)); pos = np.empty(n * (n - 1), np.int64)
    c = 0
    for i in range(n):
        for j in range(n):
            if i != j:
                v[c] = D[i, j]; pos[c] = i * n + j; c += 1
    o = np.argsort(v, kind='mergesort')
    return v[o], pos[o]


@njit
def entropy_curve(v, pos, n):
    """Entropy of the 2 x 2 patterns after each cell has been switched on, nearest first (NaN inside ties)."""
    N = n * (n - 1)
    code = np.zeros((n, n), np.int64)
    blocks = (n - 1) ** 2 - (n - 1) - 2 * (n - 2)
    clogc = np.zeros(blocks + 1)
    for c in range(1, blocks + 1):
        clogc[c] = c * np.log(c)
    count = np.zeros(16, np.int64); count[0] = blocks
    S = np.full(N, np.nan)
    for q in range(N):
        r, c = pos[q] // n, pos[q] % n
        for di in range(2):
            for dj in range(2):
                i, j = r - di, c - dj
                if 0 <= i < n - 1 and 0 <= j < n - 1 and abs(i - j) > 1:
                    count[code[i, j]] -= 1
                    code[i, j] |= 1 << (2 * di + dj)
                    count[code[i, j]] += 1
        if q == N - 1 or v[q + 1] > v[q]:
            t = 0.0
            for k in range(16):
                t += clogc[count[k]]
            S[q] = np.log(blocks) - t / blocks
    return S


@njit
def most_varied(D):
    """(number of recurrent cells, entropy, lowest and highest recurrence rate with at least 99% of that entropy)."""
    n = D.shape[0]
    v, pos = _sorted_cells(D)
    S = entropy_curve(v, pos, n)
    N, best = len(v), 0
    top = -1.0
    for q in range(N):
        if S[q] > top + 1e-12:
            top, best = S[q], q
    lo, hi = best, best
    for q in range(N):
        if S[q] >= 0.99 * top:
            lo = min(lo, q); hi = max(hi, q)
    return best + 1, top, (lo + 1) / N, (hi + 1) / N


@njit
def chosen_by_entropy(D):
    """D (windows, dissimilarities, n, n) -> (windows, dissimilarities, 4): recurrence rate, entropy, plateau low, high."""
    B, K, n, _ = D.shape
    out = np.empty((B, K, 4))
    for b in range(B):
        for d in range(K):
            c, top, lo, hi = most_varied(D[b, d])
            out[b, d] = np.array([c / (n * (n - 1)), top, lo, hi])
    return out


@njit
def _ranks_in_columns(D):
    n = D.shape[0]
    rank = np.empty((n, n), np.int64)
    for j in range(n):
        col = D[:, j].copy(); col[j] = np.inf
        o = np.argsort(col, kind='mergesort')
        for r in range(n):
            rank[o[r], j] = r
    return rank


@njit
def _below(D, cutoff, R):
    n = D.shape[0]
    for i in range(n):
        for j in range(n):
            R[i, j] = i != j and D[i, j] <= cutoff


@njit
def all_plots(D, radius, shares, full, full_beta, R):
    """Fill R (len(PLOTS), n, n). radius: one cutoff per share, then one for `full`."""
    n = D.shape[0]
    pairs = n * (n - 1) // 2
    v, pos = _sorted_cells(D)
    rank = _ranks_in_columns(D)
    p = 0
    for s in range(len(shares)):
        k = max(1, int(round(shares[s] * (n - 1))))
        _below(D, radius[s], R[p])
        _below(D, v[2 * max(1, int(round(k * n / 2))) - 1], R[p + 1])
        for i in range(n):
            for j in range(n):
                R[p + 2, i, j] = rank[i, j] < k and i != j
                R[p + 3, i, j] = rank[i, j] < k and rank[j, i] < k and i != j
        p += 4
    _below(D, v[most_varied(D)[0] - 1], R[p])
    _below(D, radius[len(shares)], R[p + 1])
    _below(D, v[2 * max(1, int(round(full * pairs))) - 1], R[p + 2])
    k = int(round(full * (n - 1)))
    for i in range(n):
        for j in range(n):
            R[p + 3, i, j] = rank[i, j] < k and i != j
    _below(D, v[2 * max(1, int(round(full_beta * pairs))) - 1], R[p + 4])


@njit
def measure_windows(D, radius, shares, full, full_beta):
    """D (windows, dissimilarities, n, n), radius (dissimilarities, shares + 1), full_beta (dissimilarities)
    -> (windows, dissimilarities, len(PLOTS), 14). Dissimilarities 0 and 1 must be raw and log Euclidean."""
    B, K, n, _ = D.shape
    P = 4 * len(shares) + 5
    out = np.empty((B, K, P, 14), np.float32)
    R = np.zeros((K, P, n, n), np.bool_)
    for b in range(B):
        for d in range(K):
            all_plots(D[b, d], radius[d], shares, full, full_beta[d], R[d])
        for d in range(K):                                            # all plots first: the overlaps need raw and log
            out[b, d] = kernel.measures(R[d], R[0], R[1])
    return out


def radii(D, shares, full):
    """Fixed radius per dissimilarity: the pooled quantile of all distances in D (windows, dissimilarities, n, n)."""
    n = D.shape[2]
    off = ~np.eye(n, dtype=bool)
    k = np.maximum(1, np.round(np.asarray(shares) * (n - 1)))
    return np.array([np.quantile(D[:, d][:, off].ravel(), [*(k / (n - 1)), full]) for d in range(D.shape[1])])
