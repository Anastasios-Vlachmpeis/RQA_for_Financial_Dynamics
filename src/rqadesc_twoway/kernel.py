"""All measures of one plot in a single compiled pass (needs numba). Same definitions as geobench.rqa.rqa_batch,
rqadesc.geometry.plot_measures and rqadesc.k2.k2_batch; selfcheck compares them."""
import numpy as np
from numba import njit


@njit
def _add_run(hist, length):
    if length:
        hist[length] += 1


@njit
def _shares(hist, n):
    pts = long_pts = n_long = 0
    for l in range(1, n + 1):
        pts += hist[l] * l
        if l >= 2:
            long_pts += hist[l] * l
            n_long += hist[l]
    return (long_pts / pts if pts else 0.0), (long_pts / n_long if n_long else 0.0), n_long


@njit
def _jaccard(R, A, n):
    both = either = 0
    for i in range(n):
        for j in range(n):
            both += R[i, j] & A[i, j]
            either += R[i, j] | A[i, j]
    return both / either if either else 1.0


@njit
def measures(R, R_raw, R_log):
    """Batch of plots (B, n, n) bool -> (B, 14): the 12 METRICS, K2, and whether K2 could be estimated."""
    B, n, _ = R.shape
    out = np.empty((B, 14))
    for b in range(B):
        P = R[b]
        hd, hv, hh = np.zeros(n + 1, np.int64), np.zeros(n + 1, np.int64), np.zeros(n + 1, np.int64)
        tot = one_way = 0
        for i in range(n):
            v = h = 0
            for j in range(n):
                if P[j, i]:
                    v += 1
                else:
                    _add_run(hv, v); v = 0
                if P[i, j]:
                    h += 1
                    tot += 1
                    one_way += not P[j, i]
                else:
                    _add_run(hh, h); h = 0
            _add_run(hv, v); _add_run(hh, h)
        for k in range(1, n):
            u = l = 0
            for i in range(n - k):
                if P[i, i + k]:
                    u += 1
                else:
                    _add_run(hd, u); u = 0
                if P[i + k, i]:
                    l += 1
                else:
                    _add_run(hd, l); l = 0
            _add_run(hd, u); _add_run(hd, l)
        rr = tot / (n * (n - 1))
        det, mean_len, n_long = _shares(hd, n)
        entr, lmax = 0.0, 0
        for l in range(1, n + 1):
            if hd[l]:
                lmax = l
                if l >= 2:
                    p = hd[l] / n_long
                    entr -= p * np.log(p)
        lam, tt, _ = _shares(hv, n)
        lam_h, tt_h, _ = _shares(hh, n)
        # K2: minus the slope of ln C_l, l = 1..6, over points with at least 10 counts
        sw = sx = sy = sxx = sxy = 0.0
        for l in range(1, 7):
            cnt = 0
            for q in range(l, n + 1):
                cnt += hd[q] * (q - l + 1)
            if cnt >= 10:
                m = n - l + 1
                y = np.log(cnt / (m * m - m))
                sw += 1; sx += l; sy += y; sxx += l * l; sxy += l * y
        ok = sw >= 3
        k2 = -(sxy - sx * sy / sw) / (sxx - sx * sx / sw) if ok else -np.log(max(rr, 1 / (n * (n - 1))))
        out[b] = np.array([rr, det, mean_len, lmax, entr, lam, tt, lam_h, tt_h, one_way / tot if tot else 0.0,
                           _jaccard(P, R_raw[b], n), _jaccard(P, R_log[b], n), k2, ok])
    return out
