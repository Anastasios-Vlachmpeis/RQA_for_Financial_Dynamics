"""Method 1: Purged causal analogue kernel / k-NN cross-validation over uniform (m, tau)."""
import numpy as np

from parameter_selection import common


def fit_select_method1(
    x: np.ndarray,
    origins: np.ndarray,
    y: np.ndarray,
    fit_idx: np.ndarray,
    score_idx: np.ndarray | None = None,
    window: int = 126,
    horizon: int = 1,
    max_m: int = 6,
    max_lag: int = 22,
    max_tau: int | None = None,
    max_span_frac: float = 0.25,
    beta: float | str = 'log_euc',
    k: int = 20,
    pool: str = 'history',
    kernel: str = 'uniform',
    half_life: float | None = None,
    criterion: str = 'crps',
    min_train_refs: int = 60,
) -> dict:
    """Select uniform (m*, tau*) strictly on `fit_idx` via 1-SE rule, then optionally score `score_idx`.

    All candidates share the exact same query set and causal exclusion gap `theiler_excl = max(horizon, span_cap + 1)`
    so short-span embeddings cannot gain a recency advantage over longer-span embeddings.
    """
    if criterion not in ('crps', 'qlike'):
        raise ValueError(f"criterion must be 'crps' or 'qlike', got {criterion!r}")

    x = np.asarray(x, dtype=float)
    origins = np.asarray(origins, dtype=int)
    y = np.asarray(y, dtype=float)
    fit_idx = np.asarray(fit_idx, dtype=int)

    candidates = common.uniform_grid(
        window=window, max_m=max_m, max_lag=max_lag, max_tau=max_tau, max_span_frac=max_span_frac,
    )
    span_cap = max((m - 1) * tau for m, tau in candidates)
    theiler_excl = max(int(horizon), span_cap + 1)

    fit_origins = origins[fit_idx]
    fit_y = y[fit_idx]
    med_fit = float(np.median(x[fit_origins]))
    P = common.pairwise_lag0(x, beta=beta, scale=med_fit)

    # Determine common valid training query subset so every candidate is compared on identical days
    k_fit = int(k) if pool == 'history' else max(3, min(int(k), (window - 1 - span_cap - theiler_excl) // 3))
    min_refs = max(k_fit, int(min_train_refs)) if pool == 'history' else k_fit
    age_fit = fit_origins[:, None] - fit_origins[None, :]
    if pool == 'history':
        avail = (age_fit >= theiler_excl).sum(axis=1)
    else:
        max_age = window - 1 - span_cap
        avail = ((age_fit >= theiler_excl) & (age_fit <= max_age)).sum(axis=1)
    q_mask = avail >= min_refs
    if not np.any(q_mask):
        # Fallback for short synthetic series
        q_mask = avail >= k_fit
    q_fit_origins = fit_origins[q_mask]
    q_fit_y = fit_y[q_mask]

    crps_mat = np.empty((len(candidates), len(q_fit_origins)), dtype=float)
    qlike_mat = np.empty((len(candidates), len(q_fit_origins)), dtype=float)

    for ci, (m, tau) in enumerate(candidates):
        lags = common.lags_for(m, tau)
        D_fit = common.lag_set_distances(P, q_fit_origins, fit_origins, lags)
        ev = common.analogue_losses(
            D_fit, q_fit_origins, fit_origins, q_fit_y, fit_y,
            k=k_fit, theiler_excl=theiler_excl, pool=pool,
            window=window, max_lag_cap=span_cap, kernel=kernel, half_life=half_life,
        )
        crps_mat[ci] = ev['crps_daily']
        qlike_mat[ci] = ev['qlike_daily']

    loss_mat = crps_mat if criterion == 'crps' else qlike_mat
    sel = common.select_1se(candidates, loss_mat, h=horizon)
    sel_table = sel['table'].copy()
    sel_table['m'] = [c[0] for c in candidates]
    sel_table['tau'] = [c[1] for c in candidates]
    sel_table['span'] = [(c[0] - 1) * c[1] for c in candidates]
    sel_table['fit_crps'] = crps_mat.mean(axis=1)
    sel_table['fit_qlike'] = qlike_mat.mean(axis=1)

    m_star, tau_star = sel['selected']
    lags_star = common.lags_for(m_star, tau_star)

    out = dict(
        m=m_star,
        tau=tau_star,
        lags=lags_star,
        raw_min=sel['raw_min'],
        criterion=criterion,
        k_used=k_fit,
        theiler_excl=theiler_excl,
        fit_crps=float(crps_mat[sel['sel_idx']].mean()),
        fit_qlike=float(qlike_mat[sel['sel_idx']].mean()),
        grid_table=sel_table,
    )

    if score_idx is not None and len(score_idx):
        score_idx = np.asarray(score_idx, dtype=int)
        out.update(evaluate_lags_oos(
            P, origins, y, fit_idx, score_idx, lags_star,
            k=k_fit, theiler_excl=theiler_excl, pool=pool,
            window=window, max_lag_cap=span_cap, kernel=kernel, half_life=half_life,
        ))
    return out


def evaluate_lags_oos(
    P: np.ndarray,
    origins: np.ndarray,
    y: np.ndarray,
    fit_idx: np.ndarray,
    score_idx: np.ndarray,
    lags: tuple[int, ...],
    k: int = 20,
    theiler_excl: int = 23,
    pool: str = 'history',
    window: int = 126,
    max_lag_cap: int = 22,
    kernel: str = 'uniform',
    half_life: float | None = None,
) -> dict:
    """Evaluate a frozen lag tuple out-of-sample on `score_idx` using strictly causal past origins."""
    # All known origins up to the end of score_idx; analogue_losses masks j > t - theiler_excl
    all_valid = np.unique(np.concatenate([np.asarray(fit_idx, dtype=int), np.asarray(score_idx, dtype=int)]))
    if pool == 'window':
        # Include intermediate valid origins between fit_idx and score_idx so rolling windows have full history
        lo = int(np.min(fit_idx))
        hi = int(np.max(score_idx))
        all_valid = np.arange(lo, hi + 1, dtype=int)
    q_o = origins[score_idx]
    q_y = y[score_idx]
    r_o = origins[all_valid]
    r_y = y[all_valid]

    D_sc = common.lag_set_distances(P, q_o, r_o, lags)
    ev = common.analogue_losses(
        D_sc, q_o, r_o, q_y, r_y,
        k=k, theiler_excl=theiler_excl, pool=pool,
        window=window, max_lag_cap=max_lag_cap, kernel=kernel, half_life=half_life,
    )
    return dict(
        score_qlike=ev['qlike'],
        score_crps=ev['crps'],
        score_qlike_daily=ev['qlike_daily'],
        score_crps_daily=ev['crps_daily'],
        score_forecast=ev['forecast'],
    )
