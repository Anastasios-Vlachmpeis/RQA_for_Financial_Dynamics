"""Validation harness for DifferentiableBetaRP as a parameter selector for (m, τ, W, β).

Removes HAR from inside the model so gradients are not starved by a strong linear offset:
  Test 1 (Synthetic ground-truth recovery): known sparse lags, known short vs long regime memory,
          and multiplicative jump-fade vs additive-noise β preference, each run from flat uniform
          lags and dual opposite (β, half_life) initializations.
  Test 2 (Standalone rv5 forecasting): persistence-anchored (log rv5[t] + delta, zero HAR terms)
          comparing AMI+FNN, fixed (m=4, τ=1), and dual-start differentiable selectors; HAR QLIKE
          is logged purely as a passive reference ruler outside every model.
"""
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view

from learned_beta_plots import data, train
from recplay.embedding import average_mutual_information, false_nearest_fraction, first_local_minimum


def synth_sparse_lags(n: int = 2600, lags: tuple[int, ...] = (0, 5, 12),
                      coefs: tuple[float, ...] = (0.35, 0.35, 0.25),
                      sigma: float = 0.25, seed: int = 10) -> np.ndarray:
    """Strictly positive log-AR process driven exclusively by `lags`."""
    rng = np.random.default_rng(seed)
    burn = 200
    total = n + burn
    z = np.zeros(total, dtype=float)
    eps = rng.normal(0.0, sigma, size=total)
    max_l = max(lags)
    for t in range(max_l, total - 1):
        z[t + 1] = sum(c * z[t - l] for l, c in zip(lags, coefs)) + eps[t]
    return np.exp(z[burn:])


def synth_markov_memory(n: int = 2600, mean_dwell: float = 18.0,
                        levels: tuple[float, float] = (0.35, 3.5),
                        ar_phi: float = 0.65, sigma: float = 0.22, seed: int = 20) -> np.ndarray:
    """Two-state Markov switching positive variance series with controllable regime dwell time."""
    rng = np.random.default_rng(seed)
    p_switch = 1.0 / mean_dwell
    state = 0
    z = np.zeros(n + 200, dtype=float)
    eps = rng.normal(0.0, sigma, size=n + 200)
    log_lv = np.log(levels)
    for t in range(1, n + 200):
        if rng.random() < p_switch:
            state = 1 - state
        z[t] = (1.0 - ar_phi) * log_lv[state] + ar_phi * z[t - 1] + eps[t]
    return np.exp(z[200:])


def synth_jump_fade(n: int = 2600, jump_prob: float = 0.03, jump_size: float = 2.0,
                    decay: float = 0.85, mult_noise: float = 0.20,
                    add_noise: float = 0.0, seed: int = 30) -> np.ndarray:
    """Asymmetric fast-jump / slow-fade positive variance process with multiplicative or additive noise."""
    rng = np.random.default_rng(seed)
    total = n + 200
    h = np.zeros(total, dtype=float)
    for t in range(1, total):
        j = jump_size if rng.random() < jump_prob else 0.0
        h[t] = decay * h[t - 1] + j
    latent = np.exp(h[200:])
    if mult_noise > 0.0:
        latent = latent * np.exp(rng.normal(-0.5 * mult_noise ** 2, mult_noise, size=n))
    if add_noise > 0.0:
        latent = np.maximum(latent + rng.normal(0.0, add_noise, size=n), 1e-3)
    return latent


def series_windows(x: np.ndarray, window: int = 126, horizon: int = 1) -> dict:
    """Build rolling windows and persistence log-anchor log(x[t]) (no HAR terms)."""
    x = np.asarray(x, dtype=float)
    win = sliding_window_view(x, window + horizon)
    w_in = win[:, :window].copy()
    y = win[:, window:].mean(axis=1)
    pers_log = np.log(w_in[:, -1])
    origins = np.arange(window - 1, len(x) - horizon)
    return dict(win=w_in, y=y, pers_log=pers_log, origins=origins, window=window, horizon=horizon)


def select_ami_fnn(x_train: np.ndarray, max_lag: int = 22, max_m: int = 6,
                   fnn_thresh: float = 0.05, max_points: int = 1500) -> tuple[int, int, tuple[int, ...]]:
    """Classical AMI + Kennel FNN selector fitted strictly on training data (clamped to max_lag)."""
    x = np.asarray(x_train, dtype=float)
    if len(x) > max_points:
        x = x[-max_points:]
    lx = np.log(np.maximum(x, 1e-12))
    ami = average_mutual_information(lx, max_lag=min(max_lag, 20))
    tau = first_local_minimum(ami)
    if tau is None:
        tau = int(np.argmin(ami[1:]) + 1)
    tau = int(np.clip(tau, 1, max(1, max_lag // 2)))

    max_m_fit = max(1, min(max_m, max_lag // tau + 1))
    fnn = false_nearest_fraction(lx, tau=tau, max_m=max_m_fit, theiler=max(1, tau))
    below = np.flatnonzero(fnn < fnn_thresh)
    m = int(below[0] + 1) if below.size else int(np.argmin(fnn) + 1)
    lags = tuple(k * tau for k in range(m))
    return m, tau, lags


def run_synthetic_recovery(
    window: int = 126,
    max_lag: int = 22,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 2e-3,
    rp_lr: float = 3e-2,
    lag_entropy_weight: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Test 1: Ground-truth recovery from flat uniform lags & dual opposite (β, h) initializations."""
    tasks = {
        'sparse_lags_0_5_12': synth_sparse_lags(lags=(0, 5, 12), seed=10),
        'fast_memory_dwell15': synth_markov_memory(mean_dwell=15.0, seed=20),
        'slow_memory_dwell90': synth_markov_memory(mean_dwell=90.0, seed=21),
        'mult_jump_fade': synth_jump_fade(mult_noise=0.22, add_noise=0.0, seed=30),
        'add_noise_jump_fade': synth_jump_fade(mult_noise=0.0, add_noise=0.45, seed=31),
    }

    arms = [
        ('fixed_4_1_euc', dict(geometry='euc_rp', use_decay=False, learn_lags=False, fixed_lags=(0, 1, 2, 3))),
        ('ami_fnn_euc', None),
        ('diff_low_start', dict(geometry='beta_rp', use_decay=True, learn_lags=True, lag_init='uniform',
                                beta_init=0.2, half_life_init=15.0)),
        ('diff_high_start', dict(geometry='beta_rp', use_decay=True, learn_lags=True, lag_init='uniform',
                                 beta_init=4.0, half_life_init=90.0)),
    ]

    rows, histories = [], {}
    for task_name, series in tasks.items():
        sw = series_windows(series, window=window, horizon=1)
        n = len(sw['y'])
        split = int(0.7 * n)
        fit_idx = np.arange(0, split - window)   # strict purge gap >= W
        score_idx = np.arange(split, n)

        m_ami, tau_ami, ami_lags = select_ami_fnn(series[:split], max_lag=max_lag)
        pers_q = float(np.mean(sw['y'][score_idx] / np.exp(sw['pers_log'][score_idx])
                               - np.log(sw['y'][score_idx] / np.exp(sw['pers_log'][score_idx])) - 1.0))

        for arm_name, cfg in arms:
            if arm_name == 'ami_fnn_euc':
                cfg = dict(geometry='euc_rp', use_decay=False, learn_lags=False, fixed_lags=ami_lags)
            torch.manual_seed(seed)
            model = train.build_arm(window=window, max_lag=max_lag, **cfg)
            res = train.fit_fold(
                model, sw['win'], sw['y'], sw['pers_log'], fit_idx, score_idx,
                epochs=epochs, batch_size=batch_size, lr=lr, rp_lr=rp_lr,
                lag_entropy_weight=lag_entropy_weight if cfg.get('learn_lags') else 0.0,
                cosine_schedule=True, record_history=True, seed=seed, device=device,
            )
            learned = res['learned']
            w = np.asarray(learned['lag_weights'][0])
            row = dict(
                task=task_name, arm=arm_name, pers_qlike=pers_q,
                qlike=res['qlike'], delta_vs_pers=res['delta_qlike'],
                beta=learned['beta'][0],
                half_life=learned['half_life'][0] if 'half_life' in learned else np.nan,
                soft_rr=learned['soft_rr'][0],
                top3_lags=str(learned['top_lags'][0][:3]),
                mass_0_5_12=float(w[[0, 5, 12]].sum()),
                ami_mtau=f'({m_ami},{tau_ami})' if arm_name == 'ami_fnn_euc' else '',
            )
            rows.append(row)
            histories[(task_name, arm_name)] = res['history']

    return pd.DataFrame(rows), histories


def run_standalone_rv5(
    data_dir,
    mode: str = 'dev',
    symbols: tuple[str, ...] = tuple(data.SYMBOLS),
    window: int = 126,
    max_lag: int = 22,
    horizon: int = 1,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 2e-3,
    rp_lr: float = 3e-2,
    lag_entropy_weight: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Test 2: Standalone rv5 forecasting (persistence anchor only; HAR logged passively)."""
    panel = data.load_panel(data_dir, mode=mode)
    rows, traces = [], []

    for sym in symbols:
        mkt = data.market_windows(panel.loc[sym], window=window, horizon=horizon)
        folds = data.expanding_folds(mkt, mode=mode, purge_windows=True)
        pers_log = np.log(mkt['win'][:, -1])

        for fold_name, fit_idx, score_idx in folds:
            # Passive HAR reference (NOT fed into any model)
            har_lp = data.fit_har_log_pred(mkt['har_x'], mkt['y'], fit_idx)
            r_har = mkt['y'][score_idx] / np.exp(har_lp[score_idx])
            har_ref_qlike = float(np.mean(r_har - np.log(r_har) - 1.0))

            # Fit AMI+FNN strictly on training rv5 up to last fit origin
            train_rv = mkt['win'][fit_idx, -1]
            m_ami, tau_ami, ami_lags = select_ami_fnn(train_rv, max_lag=max_lag)

            arms = [
                ('fixed_4_1_euc', dict(geometry='euc_rp', use_decay=False, learn_lags=False, fixed_lags=(0, 1, 2, 3))),
                ('ami_fnn_euc', dict(geometry='euc_rp', use_decay=False, learn_lags=False, fixed_lags=ami_lags)),
                ('diff_low_start', dict(geometry='beta_rp', use_decay=True, learn_lags=True, lag_init='uniform',
                                        beta_init=0.2, half_life_init=15.0)),
                ('diff_high_start', dict(geometry='beta_rp', use_decay=True, learn_lags=True, lag_init='uniform',
                                         beta_init=4.0, half_life_init=90.0)),
            ]

            for arm_name, cfg in arms:
                torch.manual_seed(seed)
                model = train.build_arm(window=window, max_lag=max_lag, **cfg)
                res = train.fit_fold(
                    model, mkt['win'], mkt['y'], pers_log, fit_idx, score_idx,
                    epochs=epochs, batch_size=batch_size, lr=lr, rp_lr=rp_lr,
                    lag_entropy_weight=lag_entropy_weight if cfg.get('learn_lags') else 0.0,
                    cosine_schedule=True, seed=seed, device=device,
                )
                learned = res['learned']
                rows.append(dict(
                    symbol=sym, fold=fold_name, arm=arm_name, n=len(score_idx),
                    qlike=res['qlike'], pers_qlike=res['har_qlike'],
                    delta_vs_pers=res['delta_qlike'], har_ref_qlike=har_ref_qlike,
                    beta=learned['beta'][0],
                    half_life=learned['half_life'][0] if 'half_life' in learned else np.nan,
                    soft_rr=learned['soft_rr'][0],
                    top3_lags=str(learned['top_lags'][0][:3]),
                    ami_mtau=f'({m_ami},{tau_ami})' if arm_name == 'ami_fnn_euc' else '',
                ))
                traces.append(dict(symbol=sym, fold=fold_name, arm=arm_name, **learned))

    return pd.DataFrame(rows), traces
