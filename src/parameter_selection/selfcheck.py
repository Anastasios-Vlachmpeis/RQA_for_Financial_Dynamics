"""Fast deterministic unit tests for parameter_selection. Run: python -m parameter_selection.selfcheck."""
import numpy as np

from parameter_selection import (
    add_lags_one_by_one as method2,
    common,
    ridge_and_surrogate_tests as method3,
    uniform_lags_by_prediction as method1,
)


def run() -> dict:
    results = {}
    rng = np.random.default_rng(123)

    # 1. uniform_grid deduplicates m=1, respects span_cap <= floor(0.25 * W), and sorts by parsimony
    grid = common.uniform_grid(window=63, max_m=6, max_lag=22, max_span_frac=0.25)
    m1_pairs = [p for p in grid if p[0] == 1]
    spans_ok = all((m - 1) * tau <= 15 for m, tau in grid)
    order_keys = [(m, (m - 1) * tau, tau) for m, tau in grid]
    results['uniform_grid deduplicates m=1, enforces span<=0.25*W, parsimony-sorted'] = (
        m1_pairs == [(1, 1)] and spans_ok and order_keys == sorted(order_keys)
    )

    # 2. Causal state dating & lag_set_distances exact agreement across beta
    win = rng.uniform(0.2, 4.0, size=(5, 30))
    lags = (0, 3, 7)
    st = common.window_states(win, lags)
    causal_ok = (
        st.shape == (5, 23, 3)
        and np.allclose(st[:, -1, 0], win[:, -1])
        and np.allclose(st[:, -1, 1], win[:, -4])
        and np.allclose(st[:, -1, 2], win[:, -8])
    )
    x_s = rng.uniform(0.2, 4.0, size=60)
    q_idx = np.arange(15, 35)
    r_idx = np.arange(10, 40)
    dist_ok = True
    for b in ('log_euc', 0.0, 1.0, 2.0, 3.5):
        P = common.pairwise_lag0(x_s, beta=b, scale=1.5)
        D_fast = common.lag_set_distances(P, q_idx, r_idx, lags)
        xs = x_s / 1.5
        sq = np.column_stack([xs[q_idx - l] for l in lags])
        sr = np.column_stack([xs[r_idx - l] for l in lags])
        D_ref = common.elem_divergence(sq[:, None, :], sr[None, :, :], beta=b).mean(axis=-1)
        dist_ok = dist_ok and np.allclose(D_fast, D_ref, atol=1e-12)
    results['causal window_states & lag_set_distances exactness across beta'] = bool(causal_ok and dist_ok)

    # 3. Causal + Theiler exclusion invariance (corrupting future/forbidden targets changes output by exact 0)
    P0 = common.pairwise_lag0(x_s, beta='log_euc')
    D0 = common.lag_set_distances(P0, q_idx, r_idx, (0, 2))
    y_true = rng.uniform(0.2, 3.0, size=len(x_s))
    ev1 = common.analogue_losses(D0, q_idx, r_idx, y_true[q_idx], y_true[r_idx], k=4, theiler_excl=5)
    # Perturb every r_idx > min_possible_future for a single query check
    q_single = np.array([30])
    r_all = np.arange(5, 45)
    D_single = common.lag_set_distances(P0, q_single, r_all, (0, 2))
    y_r1 = y_true[r_all].copy()
    y_r2 = y_r1.copy()
    y_r2[r_all > 30 - 5] = 999999.0  # corrupt everything inside Theiler band and future
    e_a = common.analogue_losses(D_single, q_single, r_all, y_true[q_single], y_r1, k=5, theiler_excl=5)
    e_b = common.analogue_losses(D_single, q_single, r_all, y_true[q_single], y_r2, k=5, theiler_excl=5)
    crps_nonneg = bool((ev1['crps_daily'] >= -1e-12).all() and (ev1['qlike_daily'] >= -1e-12).all())
    results['strict causal + Theiler invariance & non-negative CRPS/QLIKE'] = bool(
        crps_nonneg and np.allclose(e_a['forecast'], e_b['forecast'], atol=0.0)
        and np.allclose(e_a['crps_daily'], e_b['crps_daily'], atol=0.0)
    )

    # 4. 1-SE parsimony selector picks simpler candidate within 1 NW SE and higher candidate beyond 1 NW SE
    n_obs = 400
    base_noise = rng.normal(0.0, 1.0, size=n_obs)
    iid_jit = np.random.default_rng(99).normal(0.0, 0.6, size=n_obs)
    iid_jit = iid_jit - iid_jit.mean()             # zero-mean i.i.d. noise with SE ~ 0.6 / 20 = 0.03
    d_within = 0.01 + iid_jit                      # mean = +0.01 <= SE (~0.03) -> within 1 SE
    d_outside = 0.20 + iid_jit                     # mean = +0.20 > SE (~0.03) -> outside 1 SE
    s_in = common.select_1se(['simple', 'complex'], np.vstack([base_noise + d_within, base_noise]))
    s_out = common.select_1se(['simple', 'complex'], np.vstack([base_noise + d_outside, base_noise]))
    ci_lo, ci_hi = common.block_bootstrap_ci(np.ones(37) * 0.5, block_len=8, n_boot=200, seed=1)
    boot_ok = np.isclose(ci_lo, 0.5) and np.isclose(ci_hi, 0.5)
    results['select_1se parsimony tie-break & circular block_bootstrap_ci'] = bool(
        s_in['selected'] == 'simple' and s_out['selected'] == 'complex' and boot_ok
    )

    # 5. Method 2B KSG CMI: zero on Markov chain X_{t-4} -> X_t -> X_{t+1} | X_t, positive on true lag-5
    n_cmi = 700
    z_ar1 = np.zeros(n_cmi)
    z_sp = np.zeros(n_cmi)
    eps = rng.normal(0.0, 0.3, size=n_cmi)
    for t in range(6, n_cmi - 1):
        z_ar1[t + 1] = 0.75 * z_ar1[t] + eps[t]
        z_sp[t + 1] = 0.40 * z_sp[t] + 0.50 * z_sp[t - 5] + eps[t]
    orig_cmi = np.arange(20, n_cmi - 1)
    fit_cmi = np.arange(len(orig_cmi))
    r_ar1 = method2.select_nonuniform_2b_cmi(
        np.exp(z_ar1), orig_cmi, np.exp(z_ar1[orig_cmi + 1]), fit_cmi,
        window=64, max_m=4, max_lag=10, n_surr=30, seed=7,
    )
    r_sp = method2.select_nonuniform_2b_cmi(
        np.exp(z_sp), orig_cmi, np.exp(z_sp[orig_cmi + 1]), fit_cmi,
        window=64, max_m=4, max_lag=10, n_surr=30, seed=7,
    )
    results['Method 2B KSG CMI stops at (0,) on AR(1) and recovers (0, 5) on sparse lag-5'] = (
        r_ar1['lags'] == (0,) and r_sp['lags'] == (0, 5)
    )

    # 6. Banded-Theiler RQA & Method 3B IAAFT null abstention vs nonlinear detection
    rqa_f = common.window_rqa_batch(rng.uniform(0.5, 2.0, size=(8, 64)), (0, 1, 2), k=4, theiler=4)
    rqa_finite = rqa_f.shape == (8, len(common.RQA_FEATURE_NAMES)) and bool(np.isfinite(rqa_f).all())

    # Pure log-normal linear AR(1): IAAFT preserves exact distribution + linear spectrum -> must abstain
    n_lin = 1100
    z_lin = np.zeros(n_lin)
    for t in range(1, n_lin):
        z_lin[t] = 0.8 * z_lin[t - 1] + rng.normal(0.0, 0.3)
    x_lin = np.exp(z_lin)
    res_3b_lin = method3.select_method3b_iaaft(
        x_lin, np.ones(n_lin, dtype=bool), np.arange(64, n_lin),
        window=64, max_m=3, max_lag=8, max_tau=3, n_surr=7, stride=12, t_crit=2.5, seed=11,
    )

    # Deterministic chaotic logistic map + small multiplicative jitter: strong nonlinear phase coupling -> detect
    u_ch = np.empty(n_lin)
    u_ch[0] = 0.314159
    for t in range(1, n_lin):
        u_ch[t] = 3.92 * u_ch[t - 1] * (1.0 - u_ch[t - 1])
    x_ch = np.exp(0.5 + u_ch + rng.normal(0.0, 0.02, size=n_lin))
    res_3b_ch = method3.select_method3b_iaaft(
        x_ch, np.ones(n_lin, dtype=bool), np.arange(64, n_lin),
        window=64, max_m=3, max_lag=8, max_tau=3, n_surr=7, stride=12, t_crit=2.5, seed=11,
    )
    results['Method 3B banded-Theiler RQA finite, abstains on linear AR(1), detects chaotic map'] = bool(
        rqa_finite and res_3b_lin['abstain'] and (not res_3b_ch['abstain'])
    )

    return results


if __name__ == '__main__':
    out = run()
    for k, v in out.items():
        print(f'{k}: {v}')
    if not all(out.values()):
        raise SystemExit(1)
