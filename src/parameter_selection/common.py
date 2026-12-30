"""Shared causal embedding, beta-divergence, analogue CRPS/QLIKE, 1-SE, and banded-Theiler RQA utilities."""
import math
import numpy as np
import pandas as pd

from geobench import rqa as grqa
from harrqa.stats import nw_lags
from rqadesc import k2 as rk2

_LN2 = math.log(2.0)
RQA_FEATURE_NAMES = ['RR', *grqa.MEASURES, 'K2', 'ASYM']


def lags_for(m: int, tau: int) -> tuple[int, ...]:
    """Causal lag offsets (0, tau, ..., (m-1)*tau) relative to origin t."""
    if m < 1 or tau < 1:
        raise ValueError(f'm ({m}) and tau ({tau}) must be >= 1')
    return (0,) if m == 1 else tuple(r * tau for r in range(m))


def uniform_grid(
    window: int = 126,
    max_m: int = 6,
    max_lag: int = 22,
    max_tau: int | None = None,
    max_span_frac: float = 0.25,
) -> list[tuple[int, int]]:
    """Valid uniform (m, tau) pairs ordered lexicographically by (m, span=(m-1)*tau, tau).

    Deduplicates m=1 to a single (1, 1) pair and enforces (m-1)*tau <= min(max_lag, floor(window * max_span_frac)).
    """
    span_cap = min(int(max_lag), int(math.floor(window * max_span_frac)))
    tau_cap = span_cap if max_tau is None else min(span_cap, int(max_tau))
    pairs = [(1, 1)]
    for m in range(2, max_m + 1):
        for tau in range(1, tau_cap + 1):
            if (m - 1) * tau <= span_cap:
                pairs.append((m, tau))
    pairs.sort(key=lambda mt: (mt[0], (mt[0] - 1) * mt[1], mt[1]))
    return pairs


def window_states(win: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    """Build causally dated states (B, N_W, m) from rolling windows (B, W) where win[:, -1] is origin t.

    State index i in 0..N_W-1 has latest timestamp max_l + i inside the window, so i = N_W - 1 is win[:, -1].
    """
    win = np.asarray(win, dtype=float)
    lags_arr = np.asarray(sorted(set(int(l) for l in lags)), dtype=int)
    if lags_arr[0] != 0:
        raise ValueError(f'lags must include 0 as smallest offset, got {lags}')
    max_l = int(lags_arr[-1])
    w = win.shape[1]
    if w <= max_l + 2:
        raise ValueError(f'window ({w}) must exceed max(lags)+2 ({max_l + 2})')
    n_w = w - max_l
    idx = (max_l + np.arange(n_w)[:, None]) - lags_arr[None, :]
    return win[:, idx]


def elem_divergence(a: np.ndarray, b: np.ndarray, beta: float | str = 'log_euc') -> np.ndarray:
    """Element-wise directional dissimilarity d(a | b) for strictly positive arrays."""
    a = np.maximum(np.asarray(a, dtype=float), 1e-12)
    b = np.maximum(np.asarray(b, dtype=float), 1e-12)
    if beta == 'log_euc':
        diff = np.log(a) - np.log(b)
        return 0.5 * diff * diff
    if beta == 'raw_euc' or (isinstance(beta, (int, float)) and float(beta) == 2.0):
        diff = a - b
        return 0.5 * diff * diff
    bv = float(beta)
    r = a / b
    if abs(bv) < 1e-8:
        return np.maximum(r - np.log(r) - 1.0, 0.0)
    if abs(bv - 1.0) < 1e-8:
        return np.maximum(a * np.log(r) - a + b, 0.0)
    val = (np.power(a, bv) + (bv - 1.0) * np.power(b, bv) - bv * a * np.power(b, bv - 1.0)) / (bv * (bv - 1.0))
    return np.maximum(val, 0.0)


def pairwise_lag0(x: np.ndarray, beta: float | str = 'log_euc', scale: float | None = None) -> np.ndarray:
    """Precompute (T, T) lag-0 pairwise divergence matrix P_{u, v} = d_beta(x_u / scale | x_v / scale)."""
    x = np.asarray(x, dtype=float)
    if scale is not None and scale > 0:
        x = np.where(np.isfinite(x) & (x > 0), x / float(scale), 1.0)
    else:
        x = np.where(np.isfinite(x) & (x > 0), x, 1.0)
    if beta == 'log_euc':
        lx = np.log(np.maximum(x, 1e-12))
        diff = lx[:, None] - lx[None, :]
        return 0.5 * diff * diff
    return elem_divergence(x[:, None], x[None, :], beta=beta)


def lag_set_distances(
    P: np.ndarray,
    queries: np.ndarray,
    refs: np.ndarray,
    lags: tuple[int, ...],
) -> np.ndarray:
    """Mean coordinate divergence D_{q, r} = (1/|L|) sum_{l in L} P[queries[q]-l, refs[r]-l]."""
    q = np.asarray(queries, dtype=int)
    r = np.asarray(refs, dtype=int)
    acc = np.zeros((len(q), len(r)), dtype=P.dtype)
    for ell in lags:
        acc += P[np.ix_(q - int(ell), r - int(ell))]
    acc /= float(len(lags))
    return acc


def analogue_losses(
    D: np.ndarray,
    q_origins: np.ndarray,
    r_origins: np.ndarray,
    y_q: np.ndarray,
    y_r: np.ndarray,
    k: int = 20,
    theiler_excl: int = 23,
    pool: str = 'history',
    window: int = 126,
    max_lag_cap: int = 22,
    kernel: str = 'uniform',
    half_life: float | None = None,
) -> dict:
    """Causal + Theiler-purged k-NN / kernel analogue evaluation returning daily QLIKE and log-CRPS."""
    q_o = np.asarray(q_origins, dtype=int)
    r_o = np.asarray(r_origins, dtype=int)
    yq = np.asarray(y_q, dtype=float)
    yr = np.asarray(y_r, dtype=float)

    Dm = np.array(D, dtype=float, copy=True)
    age = q_o[:, None] - r_o[None, :]
    invalid = age < int(theiler_excl)
    if pool == 'window':
        max_age = int(window - 1 - max_lag_cap)
        invalid = invalid | (age > max_age)
    elif pool != 'history':
        raise ValueError(f"pool must be 'history' or 'window', got {pool!r}")
    Dm[invalid] = np.inf

    n_avail = np.isfinite(Dm).sum(axis=1)
    valid_q = n_avail >= int(k)
    if not np.any(valid_q):
        raise ValueError(f'No query origins have at least k={k} valid causal analogues (max={n_avail.max()})')

    Dv = Dm[valid_q]
    yv = yq[valid_q]
    age_v = age[valid_q]

    nn_idx = np.argpartition(Dv, int(k) - 1, axis=1)[:, :int(k)]
    row_i = np.arange(len(Dv))[:, None]
    d_nb = Dv[row_i, nn_idx]

    if kernel == 'uniform':
        w = np.full_like(d_nb, 1.0 / float(k))
    elif kernel == 'exp':
        scale = np.maximum(np.max(d_nb, axis=1, keepdims=True), 1e-12)
        w = np.exp(-d_nb / scale)
    else:
        raise ValueError(f"kernel must be 'uniform' or 'exp', got {kernel!r}")

    if half_life is not None and half_life > 0:
        w = w * np.exp(-(_LN2 / float(half_life)) * age_v[row_i, nn_idx])
    w_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    p = w / w_sum

    y_nb = yr[nn_idx]
    f_hat = np.maximum((p * y_nb).sum(axis=1), 1e-12)
    ratio = np.maximum(yv / f_hat, 1e-12)
    qlike = ratio - np.log(ratio) - 1.0

    ly_nb = np.log(np.maximum(y_nb, 1e-12))
    ly_q = np.log(np.maximum(yv, 1e-12))
    term1 = (p * np.abs(ly_nb - ly_q[:, None])).sum(axis=1)
    if kernel == 'uniform' and (half_life is None or half_life <= 0):
        k_int = ly_nb.shape[1]
        coeff = (2.0 * np.arange(1, k_int + 1) - k_int - 1.0) / float(k_int * k_int)
        term2 = (np.sort(ly_nb, axis=1) * coeff[None, :]).sum(axis=1)
    else:
        term2 = 0.5 * (p[:, :, None] * p[:, None, :] * np.abs(ly_nb[:, :, None] - ly_nb[:, None, :])).sum(axis=(1, 2))
    crps = term1 - term2

    return dict(
        valid_mask=valid_q,
        forecast=f_hat,
        qlike_daily=qlike,
        crps_daily=crps,
        qlike=float(qlike.mean()),
        crps=float(crps.mean()),
    )


def nw_se(diff: np.ndarray, h: int = 1) -> float:
    """Newey-West Bartlett standard error of the sample mean of `diff`."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n <= 1:
        return 0.0
    c = d - d.mean()
    if float(np.dot(c, c)) == 0.0:
        return 0.0
    L = min(nw_lags(h), n - 1)
    var = float(np.dot(c, c)) / n
    for lag in range(1, L + 1):
        var += 2.0 * (1.0 - lag / (L + 1.0)) * float(np.dot(c[lag:], c[:-lag])) / n
    if var <= 0.0:
        var = float(np.dot(c, c)) / n
    return float(math.sqrt(max(var, 0.0) / n))


def select_1se(candidates: list, loss_matrix: np.ndarray, h: int = 1) -> dict:
    """Select the first candidate in parsimony order whose mean loss is within 1 Newey-West SE of the minimum."""
    mat = np.asarray(loss_matrix, dtype=float)
    if mat.shape[0] != len(candidates):
        raise ValueError(f'loss_matrix rows ({mat.shape[0]}) != len(candidates) ({len(candidates)})')
    means = mat.mean(axis=1)
    best_idx = int(np.argmin(means))
    best_vec = mat[best_idx]

    rows = []
    sel_idx = None
    for idx, cand in enumerate(candidates):
        diff = mat[idx] - best_vec
        mean_diff = float(diff.mean())
        se_diff = nw_se(diff, h=h)
        ok = bool(mean_diff <= se_diff + 1e-12)
        if ok and sel_idx is None:
            sel_idx = idx
        rows.append(dict(
            idx=idx,
            candidate=cand,
            mean_loss=float(means[idx]),
            delta_vs_min=mean_diff,
            nw_se=se_diff,
            within_1se=ok,
        ))
    if sel_idx is None:
        sel_idx = best_idx
    return dict(
        selected=candidates[sel_idx],
        sel_idx=sel_idx,
        raw_min=candidates[best_idx],
        best_idx=best_idx,
        table=pd.DataFrame(rows),
    )


def block_bootstrap_ci(
    values: np.ndarray,
    block_len: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Circular moving-block bootstrap 95% confidence interval for the mean of `values`."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return (np.nan, np.nan)
    b_len = max(1, min(int(block_len), n))
    n_blocks = int(math.ceil(n / b_len))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b_len)[None, None, :]
    idx = ((starts[:, :, None] + offsets) % n).reshape(n_boot, -1)[:, :n]
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def window_lag0_matrices(win: np.ndarray, beta: float | str = 'log_euc') -> np.ndarray:
    """Precompute lag-0 pairwise divergence tensor (B, W, W) float32 once across all candidate (m, tau)."""
    win = np.asarray(win, dtype=float)
    med = np.maximum(np.median(win, axis=1, keepdims=True), 1e-12)
    wn = np.maximum(win / med, 1e-12)
    if beta == 'log_euc':
        lw = np.log(wn).astype(np.float32)
        diff = lw[:, :, None] - lw[:, None, :]
        return 0.5 * diff * diff
    return elem_divergence(wn[:, :, None], wn[:, None, :], beta=beta).astype(np.float32)


def rqa_from_lag0(
    P_win: np.ndarray,
    lags: tuple[int, ...],
    rule: str = 'FAN',
    k: int = 6,
    theiler: int = 5,
    chunk: int = 512,
) -> np.ndarray:
    """Fast banded-Theiler RQA features from precomputed lag-0 window tensor P_win (B, W, W)."""
    lags_arr = sorted(set(int(l) for l in lags))
    if lags_arr[0] != 0:
        raise ValueError(f'lags must include 0 as smallest offset, got {lags}')
    max_l = lags_arr[-1]
    w = P_win.shape[1]
    n = w - max_l
    theiler = max(1, int(theiler))
    idx = np.arange(n)
    band = np.abs(idx[:, None] - idx[None, :]) < theiler
    denom = float(max(1, int((~band).sum())))
    k_eff = max(1, min(int(k), n - 2 * theiler))
    out_parts = []

    for start in range(0, len(P_win), chunk):
        Pb = P_win[start:start + chunk]
        b_sz = len(Pb)
        Dm = np.zeros((b_sz, n, n), dtype=np.float32)
        for ell in lags_arr:
            s = max_l - ell
            Dm += Pb[:, s:s + n, s:s + n]
        Dm /= float(len(lags_arr))
        Dm[:, band] = np.inf

        if rule in ('FAN', 'mutual FAN'):
            top_idx = np.argpartition(Dm, k_eff - 1, axis=2)[:, :, :k_eff]
            F = np.zeros((b_sz, n, n), dtype=bool)
            np.put_along_axis(F, top_idx, True, axis=2)
            R = F if rule == 'FAN' else (F & F.transpose(0, 2, 1))
        elif rule == 'fixed density':
            valid_pairs = ~band
            n_valid = int(valid_pairs.sum())
            target_pairs = max(1, min(int(round(k_eff * n)), n_valid - 1))
            flat_valid = Dm[:, valid_pairs]
            thresh = np.partition(flat_valid, target_pairs - 1, axis=1)[:, target_pairs - 1]
            R = Dm <= thresh[:, None, None]
        else:
            raise ValueError(f"Unknown thresholding rule: {rule!r}")

        R[:, band] = False
        tot = R.sum(axis=(1, 2))
        rr = tot / denom
        rqa_vals = grqa.rqa_batch(R, lmin=2)
        k2_vals, _ = rk2.k2_batch(R)
        asym = np.divide((R & ~R.transpose(0, 2, 1)).sum(axis=(1, 2)), tot,
                         out=np.zeros(b_sz, dtype=float), where=tot > 0)
        out_parts.append(np.column_stack([rr, rqa_vals, k2_vals, asym]))

    return np.concatenate(out_parts, axis=0)


def window_rqa_batch(
    win: np.ndarray,
    lags: tuple[int, ...],
    beta: float | str = 'log_euc',
    rule: str = 'FAN',
    k: int = 6,
    theiler: int = 5,
    chunk: int = 256,
) -> np.ndarray:
    """Compute banded-Theiler RQA features [RR, DET, L, Lmax, ENTR, LAM, TT, LAM_h, TT_h, K2, ASYM] on (B, W)."""
    win = np.asarray(win, dtype=float)
    out_parts = []
    for start in range(0, len(win), chunk):
        P_sub = window_lag0_matrices(win[start:start + chunk], beta=beta)
        out_parts.append(rqa_from_lag0(P_sub, lags, rule=rule, k=k, theiler=theiler, chunk=chunk))
    return np.concatenate(out_parts, axis=0)
