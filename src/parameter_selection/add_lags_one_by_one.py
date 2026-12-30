"""Method 2: Sequential forward non-uniform lag selection L = (0, l_2, ..., l_m) + backward pruning.

Variant 2A: Purged causal analogue loss drop (CRPS or QLIKE) with paired Diebold-Mariano stopping gate.
Variant 2B: Target-free / intrinsic Frenzel-Pompe KSG Conditional Mutual Information with circular block-shift
            surrogate stopping gate.
"""
import math
import numpy as np
import pandas as pd
import torch
from scipy.special import digamma
from scipy.stats import norm

from harrqa.stats import dm_hln
from parameter_selection import common
from parameter_selection.uniform_lags_by_prediction import evaluate_lags_oos


def select_nonuniform_2a(
    x: np.ndarray,
    origins: np.ndarray,
    y: np.ndarray,
    fit_idx: np.ndarray,
    score_idx: np.ndarray | None = None,
    window: int = 126,
    horizon: int = 1,
    max_m: int = 6,
    max_lag: int = 22,
    max_span_frac: float = 0.25,
    beta: float | str = 'log_euc',
    k: int = 20,
    kernel: str = 'uniform',
    half_life: float | None = None,
    criterion: str = 'crps',
    dm_t_crit: float | None = None,
    fwer_alpha: float = 0.05,
    min_train_refs: int = 60,
    backward_prune: bool = True,
) -> dict:
    """Variant 2A: Greedy forward lag addition starting from L_1=(0,) + 1-SE backward pruning."""
    if criterion not in ('crps', 'qlike'):
        raise ValueError(f"criterion must be 'crps' or 'qlike', got {criterion!r}")

    x = np.asarray(x, dtype=float)
    origins = np.asarray(origins, dtype=int)
    y = np.asarray(y, dtype=float)
    fit_idx = np.asarray(fit_idx, dtype=int)

    span_cap = min(int(max_lag), int(math.floor(window * max_span_frac)))
    theiler_excl = max(int(horizon), span_cap + 1)

    fit_origins = origins[fit_idx]
    fit_y = y[fit_idx]
    med_fit = float(np.median(x[fit_origins]))
    P = common.pairwise_lag0(x, beta=beta, scale=med_fit)

    min_refs = max(int(k), int(min_train_refs))
    age_fit = fit_origins[:, None] - fit_origins[None, :]
    avail = (age_fit >= theiler_excl).sum(axis=1)
    q_mask = avail >= min_refs
    if not np.any(q_mask):
        q_mask = avail >= int(k)
    q_o = fit_origins[q_mask]
    q_y = fit_y[q_mask]

    def _eval_dist(D_mat):
        ev = common.analogue_losses(
            D_mat, q_o, fit_origins, q_y, fit_y,
            k=k, theiler_excl=theiler_excl, pool='history',
            window=window, max_lag_cap=span_cap, kernel=kernel, half_life=half_life,
        )
        vec = ev['crps_daily'] if criterion == 'crps' else ev['qlike_daily']
        return vec, ev

    # Step 1: anchor lag 0
    lags = [0]
    S_run = P[np.ix_(q_o, fit_origins)].copy()
    curr_vec, curr_ev = _eval_dist(S_run)
    steps = [dict(
        step=1, action='anchor', lag=0, lags=tuple(lags),
        fit_loss=float(curr_vec.mean()), dm_t=np.nan, p_val=np.nan,
    )]

    # Greedy forward addition using O(1) incremental distance matrix updates
    while len(lags) < int(max_m):
        remaining = [ell for ell in range(1, span_cap + 1) if ell not in lags]
        if not remaining:
            break

        best_ell, best_vec, best_mean = None, None, np.inf
        m_next = float(len(lags) + 1)
        for ell in remaining:
            D_cand = (S_run + P[np.ix_(q_o - ell, fit_origins - ell)]) / m_next
            vec, _ = _eval_dist(D_cand)
            mv = float(vec.mean())
            if mv < best_mean:
                best_mean = mv
                best_ell = ell
                best_vec = vec

        dm_stat, dm_p = dm_hln(best_vec - curr_vec, horizon)
        t_gate = float(dm_t_crit) if dm_t_crit is not None else float(norm.ppf(1.0 - fwer_alpha / max(1, len(remaining))))
        if dm_stat < -t_gate:
            lags.append(int(best_ell))
            S_run += P[np.ix_(q_o - int(best_ell), fit_origins - int(best_ell))]
            curr_vec = best_vec
            steps.append(dict(
                step=len(lags), action='add', lag=int(best_ell), lags=tuple(sorted(lags)),
                fit_loss=best_mean, dm_t=float(dm_stat), p_val=float(dm_p),
            ))
        else:
            steps.append(dict(
                step=len(lags) + 1, action='stop', lag=int(best_ell), lags=tuple(sorted(lags)),
                fit_loss=best_mean, dm_t=float(dm_stat), p_val=float(dm_p),
            ))
            break

    # Single backward-pruning pass to drop early proxy lags rendered redundant by later additions
    if backward_prune and len(lags) > 2:
        while len(lags) > 2:
            worst_ell, min_ratio, worst_vec = None, np.inf, None
            m_sub = float(len(lags) - 1)
            for ell in [l for l in lags if l != 0]:
                D_sub = (S_run - P[np.ix_(q_o - ell, fit_origins - ell)]) / m_sub
                vec_sub, _ = _eval_dist(D_sub)
                diff = vec_sub - curr_vec  # positive means removing ell hurts
                se = common.nw_se(diff, h=horizon)
                ratio = float(diff.mean()) / max(se, 1e-12)
                if ratio <= 1.0 + 1e-12 and ratio < min_ratio:
                    min_ratio = ratio
                    worst_ell = ell
                    worst_vec = vec_sub
            if worst_ell is not None:
                lags.remove(worst_ell)
                S_run -= P[np.ix_(q_o - worst_ell, fit_origins - worst_ell)]
                curr_vec = worst_vec
                steps.append(dict(
                    step=len(steps) + 1, action='prune', lag=int(worst_ell), lags=tuple(sorted(lags)),
                    fit_loss=float(curr_vec.mean()), dm_t=float(min_ratio), p_val=np.nan,
                ))
            else:
                break

    lags_star = tuple(sorted(lags))
    _, final_ev = _eval_dist(S_run / float(len(lags_star)))
    out = dict(
        variant='2A_analogue',
        m=len(lags_star),
        lags=lags_star,
        max_lag_selected=max(lags_star),
        criterion=criterion,
        fit_crps=final_ev['crps'],
        fit_qlike=final_ev['qlike'],
        trace=pd.DataFrame(steps),
    )

    if score_idx is not None and len(score_idx):
        out.update(evaluate_lags_oos(
            P, origins, y, fit_idx, np.asarray(score_idx, dtype=int), lags_star,
            k=k, theiler_excl=theiler_excl, pool='history',
            window=window, max_lag_cap=span_cap, kernel=kernel, half_life=half_life,
        ))
    return out


def _rank_normal(v: np.ndarray, seed: int = 0) -> np.ndarray:
    """Strictly monotone marginal transform to standard normal quantiles (MI-invariant, breaks ties cleanly)."""
    v = np.asarray(v, dtype=float)
    ranks = np.argsort(np.argsort(v, kind='stable'))
    z = norm.ppf((ranks + 0.5) / (len(v) + 1.0))
    rng = np.random.default_rng(seed)
    return z + rng.normal(0.0, 1e-10, size=len(v))


def _ksg_cmi_batch_x(
    D_S: torch.Tensor,
    D_Y: torch.Tensor,
    D_YS: torch.Tensor,
    X_cands: torch.Tensor,
    knn: int = 10,
) -> np.ndarray:
    """Evaluate Frenzel & Pompe (2007) KSG CMI I(Y; X_c | S) across candidate X vectors (M, N)."""
    outs = []
    psi_k = float(digamma(knn))
    chunk = 8 if D_S.shape[0] > 1000 else 16
    for start in range(0, X_cands.shape[0], chunk):
        xb = X_cands[start:start + chunk]
        D_X = torch.abs(xb[:, :, None] - xb[:, None, :])
        D_XS = torch.maximum(D_S[None, :, :], D_X)
        D_joint = torch.maximum(D_XS, D_Y[None, :, :])

        eps = torch.topk(D_joint, k=knn, dim=-1, largest=False).values[:, :, -1:]
        n_xs = (D_XS < eps).sum(dim=-1).to(torch.float32)
        n_ys = (D_YS[None, :, :] < eps).sum(dim=-1).to(torch.float32)
        n_s = (D_S[None, :, :] < eps).sum(dim=-1).to(torch.float32)
        term = torch.digamma(n_xs + 1.0) + torch.digamma(n_ys + 1.0) - torch.digamma(n_s + 1.0)
        vals = (psi_k - term.mean(dim=-1)).clamp_min(0.0).cpu().numpy()
        outs.append(vals)
    return np.concatenate(outs, axis=0)


def _ksg_cmi_local_y_surrogates(
    D_S: torch.Tensor,
    D_XS: torch.Tensor,
    Y_surr: torch.Tensor,
    knn: int = 10,
) -> np.ndarray:
    """Evaluate KSG CMI across local-in-S permuted Y surrogates (M, N) keeping D_S and D_XS exact (Runge 2018)."""
    outs = []
    psi_k = float(digamma(knn))
    chunk = 8 if D_S.shape[0] > 1000 else 16
    for start in range(0, Y_surr.shape[0], chunk):
        yb = Y_surr[start:start + chunk]
        D_Yb = torch.abs(yb[:, :, None] - yb[:, None, :])
        D_YSb = torch.maximum(D_S[None, :, :], D_Yb)
        D_joint = torch.maximum(D_XS[None, :, :], D_Yb)

        eps = torch.topk(D_joint, k=knn, dim=-1, largest=False).values[:, :, -1:]
        n_xs = (D_XS[None, :, :] < eps).sum(dim=-1).to(torch.float32)
        n_ys = (D_YSb < eps).sum(dim=-1).to(torch.float32)
        n_s = (D_S[None, :, :] < eps).sum(dim=-1).to(torch.float32)
        term = torch.digamma(n_xs + 1.0) + torch.digamma(n_ys + 1.0) - torch.digamma(n_s + 1.0)
        vals = (psi_k - term.mean(dim=-1)).clamp_min(0.0).cpu().numpy()
        outs.append(vals)
    return np.concatenate(outs, axis=0)


def _local_s_permutations(nn_s: np.ndarray, n_surr: int, rng: np.random.Generator) -> np.ndarray:
    """Runge (2018) without-replacement local permutation in S-space preserving p(X_l, S) and p(Y | S)."""
    n_pts, _ = nn_s.shape
    perms = np.empty((n_surr, n_pts), dtype=int)
    for s in range(n_surr):
        used = np.zeros(n_pts, dtype=bool)
        p = np.empty(n_pts, dtype=int)
        order = rng.permutation(n_pts)
        for i in order:
            cand = nn_s[i]
            free = cand[~used[cand]]
            chosen = int(free[rng.integers(len(free))]) if len(free) else int(i)
            p[i] = chosen
            used[chosen] = True
        perms[s] = p
    return perms


def select_nonuniform_2b_cmi(
    x: np.ndarray,
    origins: np.ndarray,
    y: np.ndarray,
    fit_idx: np.ndarray,
    score_idx: np.ndarray | None = None,
    window: int = 126,
    horizon: int = 1,
    max_m: int = 6,
    max_lag: int = 22,
    max_span_frac: float = 0.25,
    beta: float | str = 'log_euc',
    k_eval: int = 20,
    knn_cmi: int = 10,
    k_perm: int = 20,
    n_surr: int = 40,
    fwer_alpha: float = 0.01,
    cmi_min: float = 0.015,
    max_cmi_samples: int = 1800,
    device: str | None = None,
    seed: int = 42,
) -> dict:
    """Variant 2B: Frenzel-Pompe KSG CMI forward lag selector with Runge (2018) local-in-S permutation gate."""
    x = np.asarray(x, dtype=float)
    origins = np.asarray(origins, dtype=int)
    y = np.asarray(y, dtype=float)
    fit_idx = np.asarray(fit_idx, dtype=int)

    span_cap = min(int(max_lag), int(math.floor(window * max_span_frac)))
    theiler_excl = max(int(horizon), span_cap + 1)

    fit_use = fit_idx[-max_cmi_samples:] if len(fit_idx) > max_cmi_samples else fit_idx
    f_orig = origins[fit_use]
    n_pts = len(f_orig)

    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    y_np = _rank_normal(np.log(np.maximum(y[fit_use], 1e-12)), seed=seed)
    y_z = torch.tensor(y_np, dtype=torch.float32, device=dev)
    x_lags_z = {
        ell: torch.tensor(_rank_normal(np.log(np.maximum(x[f_orig - ell], 1e-12)), seed=seed + ell + 1),
                          dtype=torch.float32, device=dev)
        for ell in range(span_cap + 1)
    }

    band = torch.tensor(np.abs(f_orig[:, None] - f_orig[None, :]) < theiler_excl,
                        dtype=torch.bool, device=dev)
    D_Y = torch.abs(y_z[:, None] - y_z[None, :])

    lags = [0]
    x0 = x_lags_z[0]
    D_S = torch.abs(x0[:, None] - x0[None, :])
    D_S.masked_fill_(band, float('inf'))
    D_YS = torch.maximum(D_S, D_Y)

    rng = np.random.default_rng(seed)
    steps = [dict(step=1, action='anchor', lag=0, lags=(0,), cmi=np.nan, surr_max=np.nan, z_score=np.nan, z_gate=np.nan)]

    while len(lags) < int(max_m):
        remaining = [ell for ell in range(1, span_cap + 1) if ell not in lags]
        if not remaining:
            break

        cand_stack = torch.stack([x_lags_z[ell] for ell in remaining], dim=0)
        cmi_vals = _ksg_cmi_batch_x(D_S, D_Y, D_YS, cand_stack, knn=knn_cmi)
        best_i = int(np.argmax(cmi_vals))
        best_ell = int(remaining[best_i])
        best_cmi = float(cmi_vals[best_i])

        kp = min(int(k_perm), max(5, n_pts - 2 * theiler_excl - 1))
        nn_s = torch.topk(D_S, k=kp, dim=-1, largest=False).indices.cpu().numpy()
        perms = _local_s_permutations(nn_s, int(n_surr), rng)
        y_surr = torch.tensor(y_np[perms], dtype=torch.float32, device=dev)

        xc = x_lags_z[best_ell]
        D_XS = torch.maximum(D_S, torch.abs(xc[:, None] - xc[None, :]))
        surr_vals = _ksg_cmi_local_y_surrogates(D_S, D_XS, y_surr, knn=knn_cmi)

        surr_max = float(np.max(surr_vals))
        surr_sd = max(float(surr_vals.std(ddof=1)), 1e-6)
        z_sc = (best_cmi - float(surr_vals.mean())) / surr_sd
        z_gate = float(norm.ppf(1.0 - fwer_alpha / max(1, len(remaining))))

        if best_cmi >= float(cmi_min) and best_cmi > surr_max and z_sc > z_gate:
            lags.append(best_ell)
            D_S = D_XS.clone()
            D_S.masked_fill_(band, float('inf'))
            D_YS = torch.maximum(D_S, D_Y)
            steps.append(dict(
                step=len(lags), action='add', lag=best_ell, lags=tuple(sorted(lags)),
                cmi=best_cmi, surr_max=surr_max, z_score=float(z_sc), z_gate=z_gate,
            ))
        else:
            steps.append(dict(
                step=len(lags) + 1, action='stop', lag=best_ell, lags=tuple(sorted(lags)),
                cmi=best_cmi, surr_max=surr_max, z_score=float(z_sc), z_gate=z_gate,
            ))
            break

    lags_star = tuple(sorted(lags))
    out = dict(
        variant='2B_ksg_cmi',
        m=len(lags_star),
        lags=lags_star,
        max_lag_selected=max(lags_star),
        trace=pd.DataFrame(steps),
    )

    if score_idx is not None and len(score_idx):
        med_fit = float(np.median(x[origins[fit_idx]]))
        P = common.pairwise_lag0(x, beta=beta, scale=med_fit)
        out.update(evaluate_lags_oos(
            P, origins, y, fit_idx, np.asarray(score_idx, dtype=int), lags_star,
            k=k_eval, theiler_excl=theiler_excl, pool='history',
            window=window, max_lag_cap=span_cap, kernel='uniform',
        ))
    return out
