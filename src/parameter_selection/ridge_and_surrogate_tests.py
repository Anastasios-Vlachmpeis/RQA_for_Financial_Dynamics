"""Method 3: Shuffled-controlled closed-form Ridge (3A) and contiguous-IAAFT surrogate probe (3B)."""
import numpy as np
import pandas as pd

from harrqa.features import shuffle_within, window_stats
from recplay.surrogates import iaaft
from parameter_selection import common


def _partial_out(X_fit: np.ndarray, B_fit: np.ndarray, X_eval: np.ndarray | None = None):
    """Project columns of X orthogonal to baseline matrix B fitted strictly on `fit`."""
    coef = np.linalg.lstsq(B_fit, X_fit, rcond=None)[0]
    res_fit = X_fit - B_fit @ coef
    if X_eval is None:
        return res_fit, coef
    return res_fit, coef


def _cv_ridge_predict(
    Phi_fit: np.ndarray,
    y_fit: np.ndarray,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    n_blocks: int = 5,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Contiguous block-CV closed-form Ridge on standardized residualized RQA features.

    Returns (oof_squared_errors, best_alpha, full_fit_weights).
    """
    n, p = Phi_fit.shape
    mu = Phi_fit.mean(axis=0, keepdims=True)
    sd = np.where(Phi_fit.std(axis=0, keepdims=True) > 1e-8, Phi_fit.std(axis=0, keepdims=True), 1.0)
    Z = (Phi_fit - mu) / sd

    blocks = np.array_split(np.arange(n), min(int(n_blocks), max(2, n // 10)))
    oof_errs = np.empty((len(alphas), n), dtype=float)

    for bi, val_i in enumerate(blocks):
        tr_i = np.setdiff1d(np.arange(n), val_i, assume_unique=True)
        Z_tr, y_tr = Z[tr_i], y_fit[tr_i]
        Z_va, y_va = Z[val_i], y_fit[val_i]
        gram = Z_tr.T @ Z_tr
        rhs = Z_tr.T @ y_tr
        for ai, a in enumerate(alphas):
            w = np.linalg.solve(gram + float(a) * np.eye(p), rhs)
            oof_errs[ai, val_i] = (y_va - Z_va @ w) ** 2

    best_ai = int(np.argmin(oof_errs.mean(axis=1)))
    best_alpha = float(alphas[best_ai])
    w_full = np.linalg.solve(Z.T @ Z + best_alpha * np.eye(p), Z.T @ y_fit)
    return oof_errs[best_ai], best_alpha, (w_full, mu, sd)


def select_method3a_ridge(
    win: np.ndarray,
    har_x: np.ndarray,
    y: np.ndarray,
    fit_idx: np.ndarray,
    score_idx: np.ndarray | None = None,
    target_mode: str = 'har_abs_err',
    window: int | None = None,
    horizon: int = 1,
    max_m: int = 5,
    max_lag: int = 22,
    max_tau: int = 7,
    max_span_frac: float = 0.25,
    beta: float | str = 'log_euc',
    rule: str = 'FAN',
    k: int = 6,
    theiler: int = 5,
    n_shuffles: int = 4,
    stride: int = 5,
    precomputed: dict | None = None,
    seed: int = 42,
) -> dict:
    """Branch 3A: Select (m*, tau*) maximizing closed-form Ridge gain over within-window shuffled RPs.

    Includes an automatic abstention gate when the 95% moving-block bootstrap CI of the temporal-order
    differential covers <= 0.
    """
    if target_mode not in ('har_abs_err', 'har_resid'):
        raise ValueError(f"target_mode must be 'har_abs_err' or 'har_resid', got {target_mode!r}")

    win = np.asarray(win, dtype=float)
    har_x = np.asarray(har_x, dtype=float)
    y = np.asarray(y, dtype=float)
    fit_idx = np.asarray(fit_idx, dtype=int)
    w_len = win.shape[1] if window is None else int(window)

    # Fit log-HAR strictly on full fit_idx, then construct target & baseline controls
    ly = np.log(np.maximum(y, 1e-12))
    har_coef = np.linalg.lstsq(har_x[fit_idx], ly[fit_idx], rcond=None)[0]
    har_resid = ly - har_x @ har_coef
    target = np.abs(har_resid) if target_mode == 'har_abs_err' else har_resid

    wstats = window_stats(win)
    base_B = np.column_stack([har_x, wstats])

    fit_sub = fit_idx[::max(1, int(stride))]
    B_fit = base_B[fit_sub]
    y_fit_raw = target[fit_sub]
    base_coef = np.linalg.lstsq(B_fit, y_fit_raw, rcond=None)[0]
    y_fit_res = y_fit_raw - B_fit @ base_coef

    candidates = common.uniform_grid(
        window=w_len, max_m=max_m, max_lag=max_lag, max_tau=max_tau, max_span_frac=max_span_frac,
    )
    # Drop constant RR column under FAN / fixed density; keep the 10 geometric RQA features
    feat_cols = slice(1, None)

    neg_gain_mat = np.empty((len(candidates), len(fit_sub)), dtype=float)
    cand_models = {}

    for ci, (m, tau) in enumerate(candidates):
        lags = common.lags_for(m, tau)
        if precomputed is not None and (m, tau) in precomputed:
            phi_real_fit, phi_shuf_list, fit_pos_map = precomputed[(m, tau)]
            sub_pos = fit_pos_map[fit_sub]
            phi_real = phi_real_fit[sub_pos, feat_cols]
            phi_shufs = [ps[sub_pos, feat_cols] for ps in phi_shuf_list]
        else:
            win_fit = win[fit_sub]
            phi_real = common.window_rqa_batch(
                win_fit, lags, beta=beta, rule=rule, k=k, theiler=theiler,
            )[:, feat_cols]
            phi_shufs = [
                common.window_rqa_batch(
                    shuffle_within(win_fit, seed=seed + 100 * s + ci),
                    lags, beta=beta, rule=rule, k=k, theiler=theiler,
                )[:, feat_cols]
                for s in range(int(n_shuffles))
            ]

        phi_real_res, proj_real = _partial_out(phi_real, B_fit)
        err_real, alpha_real, ridge_real = _cv_ridge_predict(phi_real_res, y_fit_res)

        err_shuf_acc = np.zeros_like(err_real)
        for ps in phi_shufs:
            ps_res, _ = _partial_out(ps, B_fit)
            es, _, _ = _cv_ridge_predict(ps_res, y_fit_res)
            err_shuf_acc += es
        err_shuf_mean = err_shuf_acc / float(len(phi_shufs))

        # Positive gain = real RQA has lower squared error than within-window shuffled RQA
        gain_daily = err_shuf_mean - err_real
        neg_gain_mat[ci] = -gain_daily
        cand_models[(m, tau)] = (proj_real, ridge_real, alpha_real)

    sel = common.select_1se(candidates, neg_gain_mat, h=horizon)
    m_star, tau_star = sel['selected']
    best_gain_daily = -neg_gain_mat[sel['sel_idx']]
    ci_lo, ci_hi = common.block_bootstrap_ci(best_gain_daily, block_len=max(2, 10 // max(1, stride)), seed=seed)
    abstain = bool(ci_lo <= 0.0)

    tbl = sel['table'].copy()
    tbl['m'] = [c[0] for c in candidates]
    tbl['tau'] = [c[1] for c in candidates]
    tbl['mean_order_gain'] = -tbl['mean_loss']

    out = dict(
        branch='3A_shuffled_ridge',
        target_mode=target_mode,
        m=m_star,
        tau=tau_star,
        lags=common.lags_for(m_star, tau_star),
        raw_min=sel['raw_min'],
        fit_order_gain=float(best_gain_daily.mean()),
        ci95_low=ci_lo,
        ci95_high=ci_hi,
        abstain=abstain,
        grid_table=tbl,
    )

    if score_idx is not None and len(score_idx):
        score_idx = np.asarray(score_idx, dtype=int)
        B_sc = base_B[score_idx]
        y_sc_res = target[score_idx] - B_sc @ base_coef
        base_mse = float(np.mean(y_sc_res ** 2))

        if abstain:
            out['score_base_mse'] = base_mse
            out['score_rqa_mse'] = base_mse
            out['score_delta_mse'] = 0.0
        else:
            proj_r, (w_r, mu_r, sd_r), _ = cand_models[(m_star, tau_star)]
            phi_sc = common.window_rqa_batch(
                win[score_idx], common.lags_for(m_star, tau_star),
                beta=beta, rule=rule, k=k, theiler=theiler,
            )[:, feat_cols]
            phi_sc_res = phi_sc - B_sc @ proj_r
            z_sc = (phi_sc_res - mu_r) / sd_r
            pred_res = z_sc @ w_r
            rqa_mse = float(np.mean((y_sc_res - pred_res) ** 2))
            out['score_base_mse'] = base_mse
            out['score_rqa_mse'] = rqa_mse
            out['score_delta_mse'] = rqa_mse - base_mse

    return out


def precompute_market_rqa_3a(
    win: np.ndarray,
    candidates: list[tuple[int, int]],
    fit_union_idx: np.ndarray | None = None,
    beta: float | str = 'log_euc',
    rule: str = 'FAN',
    k: int = 6,
    theiler: int = 5,
    n_shuffles: int = 4,
    seed: int = 42,
) -> dict:
    """Single-pass batched RQA precomputation strictly on `fit_union_idx` (real + shuffled)."""
    n_w = len(win)
    fit_u = np.arange(n_w, dtype=int) if fit_union_idx is None else np.unique(np.asarray(fit_union_idx, dtype=int))
    pos_map = np.full(n_w, -1, dtype=int)
    pos_map[fit_u] = np.arange(len(fit_u), dtype=int)

    n_s = int(n_shuffles)
    win_fit_u = win[fit_u]
    all_w = np.concatenate([win_fit_u, *(shuffle_within(win_fit_u, seed=seed + 100 * s) for s in range(n_s))], axis=0)
    P_all = common.window_lag0_matrices(all_w, beta=beta)
    n_f = len(fit_u)
    cache = {}
    for m, tau in candidates:
        lags = common.lags_for(m, tau)
        feats = common.rqa_from_lag0(P_all, lags, rule=rule, k=k, theiler=theiler, chunk=2048).reshape(1 + n_s, n_f, -1)
        cache[(m, tau)] = (feats[0], [feats[s + 1] for s in range(n_s)], pos_map)
    return cache


def _contiguous_log_iaaft_windows(
    rv_raw: np.ndarray,
    ok_mask: np.ndarray,
    fit_origins: np.ndarray,
    window: int,
    n_surr: int,
    seed: int,
) -> list[np.ndarray]:
    """Generate IAAFT surrogates on the contiguous log-rv training prefix, then slice exact `fit_origins` windows."""
    max_t = int(np.max(fit_origins))
    rv_pre = np.asarray(rv_raw[:max_t + 1], dtype=float)
    ok_pre = np.asarray(ok_mask[:max_t + 1], dtype=bool) & np.isfinite(rv_pre) & (rv_pre > 0)

    idx_all = np.arange(max_t + 1)
    lx_valid = np.log(rv_pre[ok_pre])
    lx_contig = np.interp(idx_all, idx_all[ok_pre], lx_valid)

    rng = np.random.default_rng(seed)
    surr_wins = []
    win_idx = fit_origins[:, None] - window + 1 + np.arange(window)[None, :]
    for _ in range(int(n_surr)):
        s_lx = iaaft(lx_contig, rng=rng, n_iter=150)
        s_rv = np.exp(s_lx)
        surr_wins.append(s_rv[win_idx])
    return surr_wins


def _oof_discriminant_score(
    phi_target: np.ndarray,
    phi_refs: np.ndarray,
    blocks: list[np.ndarray],
    shrinkage: float = 0.25,
) -> np.ndarray:
    """Out-of-fold regularized Fisher discriminant score of `phi_target` (B, p) vs reference trajectories (S, B, p)."""
    n_w = len(phi_target)
    delta = phi_target - phi_refs.mean(axis=0)
    z_oof = np.empty(n_w, dtype=float)

    for val_i in blocks:
        tr_i = np.setdiff1d(np.arange(n_w), val_i, assume_unique=True)
        d_tr = delta[tr_i]
        sd_tr = np.where(d_tr.std(axis=0) > 1e-8, d_tr.std(axis=0), 1.0)
        u_tr = d_tr / sd_tr
        u_va = delta[val_i] / sd_tr

        mu_u = u_tr.mean(axis=0)
        cov_u = np.cov(u_tr, rowvar=False)
        if cov_u.ndim == 0:
            cov_u = np.array([[float(cov_u)]])
        diag_cov = np.diag(np.maximum(np.diag(cov_u), 1e-4))
        reg_cov = (1.0 - shrinkage) * cov_u + shrinkage * diag_cov + 1e-4 * np.eye(len(mu_u))
        v = np.linalg.solve(reg_cov, mu_u)
        norm_v = float(np.linalg.norm(v))
        if norm_v > 1e-12:
            v = v / norm_v
        z_oof[val_i] = u_va @ v
    return z_oof


def select_method3b_iaaft(
    rv_raw: np.ndarray,
    ok_mask: np.ndarray,
    fit_origins: np.ndarray,
    window: int = 126,
    max_m: int = 5,
    max_lag: int = 22,
    max_tau: int = 7,
    max_span_frac: float = 0.25,
    beta: float | str = 'log_euc',
    rule: str = 'FAN',
    k: int = 6,
    theiler: int = 5,
    n_surr: int = 19,
    stride: int | None = None,
    shrinkage: float = 0.25,
    n_blocks: int = 4,
    t_crit: float = 2.0,
    seed: int = 42,
) -> dict:
    """Branch 3B: Target-free out-of-fold linear discriminant probe calibrated by leave-one-surrogate-out MC Z-score."""
    fit_origins = np.asarray(fit_origins, dtype=int)
    step = max(1, (window // 2) if stride is None else int(stride))
    sub_origins = fit_origins[::step]
    if len(sub_origins) < 16:
        sub_origins = fit_origins[::max(1, len(fit_origins) // 24)]

    win_idx = sub_origins[:, None] - window + 1 + np.arange(window)[None, :]
    real_win = np.asarray(rv_raw, dtype=float)[win_idx]
    n_surr = max(5, int(n_surr))
    surr_wins = _contiguous_log_iaaft_windows(rv_raw, ok_mask, sub_origins, window, n_surr=n_surr, seed=seed)

    candidates = common.uniform_grid(
        window=window, max_m=max_m, max_lag=max_lag, max_tau=max_tau, max_span_frac=max_span_frac,
    )
    feat_cols = slice(1, None)
    n_w = len(sub_origins)
    blocks = np.array_split(np.arange(n_w), min(int(n_blocks), max(2, n_w // 4)))

    # Stack [real, surr_1, ..., surr_S] into ONE tensor ((1 + S) * n_w, W, W) so RQA runs in 1 batched call per (m, tau)
    all_wins = np.concatenate([real_win, *surr_wins], axis=0)
    P_all = common.window_lag0_matrices(all_wins, beta=beta)

    neg_proj_mat = np.empty((len(candidates), n_w), dtype=float)
    t_stats = np.empty(len(candidates), dtype=float)
    aucs = np.empty(len(candidates), dtype=float)

    s_idx_all = np.arange(n_surr)
    for ci, (m, tau) in enumerate(candidates):
        lags = common.lags_for(m, tau)
        phi_all = common.rqa_from_lag0(
            P_all, lags, rule=rule, k=k, theiler=theiler, chunk=2048,
        )[:, feat_cols].reshape(1 + n_surr, n_w, -1)
        phi_real = phi_all[0]
        phi_surrs = phi_all[1:]  # (S, n_w, p)

        z_real = _oof_discriminant_score(phi_real, phi_surrs, blocks, shrinkage=shrinkage)
        # Calibrate against exact leave-one-surrogate-out null trajectory scores under identical block CV
        null_means = np.empty(n_surr, dtype=float)
        for s in range(n_surr):
            others = phi_surrs[s_idx_all != s]
            z_s = _oof_discriminant_score(phi_surrs[s], others, blocks, shrinkage=shrinkage)
            null_means[s] = float(z_s.mean())

        real_mean = float(z_real.mean())
        null_mu = float(null_means.mean())
        null_sd = max(float(null_means.std(ddof=1)), 1e-6)
        mc_z = (real_mean - null_mu) / null_sd

        t_stats[ci] = mc_z
        aucs[ci] = float(np.mean(z_real > null_mu))
        neg_proj_mat[ci] = -(z_real - null_mu) / null_sd

    sel = common.select_1se(candidates, neg_proj_mat, h=1)
    m_star, tau_star = sel['selected']
    sel_t = float(t_stats[sel['sel_idx']])
    abstain = bool(sel_t <= float(t_crit))

    tbl = sel['table'].copy()
    tbl['m'] = [c[0] for c in candidates]
    tbl['tau'] = [c[1] for c in candidates]
    tbl['iaaft_t_stat'] = t_stats
    tbl['oof_win_rate'] = aucs

    return dict(
        branch='3B_iaaft_probe',
        m=m_star,
        tau=tau_star,
        lags=common.lags_for(m_star, tau_star),
        raw_min=candidates[int(np.argmax(t_stats))],
        iaaft_t_stat=sel_t,
        max_t_stat=float(np.max(t_stats)),
        oof_win_rate=float(aucs[sel['sel_idx']]),
        abstain=abstain,
        grid_table=tbl,
    )
