"""Sequential validation runners for Synthetic Test 1 and European rv5 dev folds (2003-2014)."""
from pathlib import Path
import numpy as np
import pandas as pd

from learned_beta_plots import data, selector as diff_sel
from parameter_selection import (
    add_lags_one_by_one as method2,
    common,
    ridge_and_surrogate_tests as method3,
    uniform_lags_by_prediction as method1,
)


def _pers_qlike(y: np.ndarray, pers_log: np.ndarray) -> float:
    r = y / np.exp(pers_log)
    return float(np.mean(r - np.log(r) - 1.0))


def run_step1_synthetic(
    window: int = 126,
    max_lag: int = 22,
    beta: float | str = 'log_euc',
    k_analogue: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Step 1: Sequential ground-truth recovery across the five diffrp synthetic tasks."""
    tasks = {
        'sparse_lags_0_5_12': diff_sel.synth_sparse_lags(lags=(0, 5, 12), seed=10),
        'fast_memory_dwell15': diff_sel.synth_markov_memory(mean_dwell=15.0, seed=20),
        'slow_memory_dwell90': diff_sel.synth_markov_memory(mean_dwell=90.0, seed=21),
        'mult_jump_fade': diff_sel.synth_jump_fade(mult_noise=0.22, add_noise=0.0, seed=30),
        'add_noise_jump_fade': diff_sel.synth_jump_fade(mult_noise=0.0, add_noise=0.45, seed=31),
    }

    rows = []
    for task_name, series in tasks.items():
        sw = diff_sel.series_windows(series, window=window, horizon=1)
        n = len(sw['y'])
        split = int(0.7 * n)
        fit_idx = np.arange(0, split - window)
        score_idx = np.arange(split, n)
        origins = sw['origins']
        y = sw['y']
        pers_q = _pers_qlike(y[score_idx], sw['pers_log'][score_idx])

        span_cap = min(max_lag, int(window * 0.25))
        theiler_excl = max(1, span_cap + 1)
        med_fit = float(np.median(series[origins[fit_idx]]))
        P = common.pairwise_lag0(series, beta=beta, scale=med_fit)

        # Baseline 1: Fixed (4, 1) analogue
        ev_fix = method1.evaluate_lags_oos(
            P, origins, y, fit_idx, score_idx, (0, 1, 2, 3),
            k=k_analogue, theiler_excl=theiler_excl, window=window, max_lag_cap=span_cap,
        )
        rows.append(dict(
            task=task_name, method='fixed_4_1', selected='(4, 1)', lags='(0, 1, 2, 3)',
            pers_qlike=pers_q, score_qlike=ev_fix['score_qlike'],
            delta_vs_pers=ev_fix['score_qlike'] - pers_q, score_crps=ev_fix['score_crps'],
            abstain=False, note='',
        ))

        # Baseline 2: Classical AMI + Kennel FNN
        m_ami, tau_ami, ami_lags = diff_sel.select_ami_fnn(series[:split], max_lag=max_lag)
        ev_ami = method1.evaluate_lags_oos(
            P, origins, y, fit_idx, score_idx, ami_lags,
            k=k_analogue, theiler_excl=theiler_excl, window=window, max_lag_cap=span_cap,
        )
        rows.append(dict(
            task=task_name, method='ami_fnn', selected=f'({m_ami}, {tau_ami})', lags=str(ami_lags),
            pers_qlike=pers_q, score_qlike=ev_ami['score_qlike'],
            delta_vs_pers=ev_ami['score_qlike'] - pers_q, score_crps=ev_ami['score_crps'],
            abstain=False, note='',
        ))

        # Method 1: Uniform (m, tau) Purged Analogue CV (CRPS + 1-SE)
        m1 = method1.fit_select_method1(
            series, origins, y, fit_idx, score_idx,
            window=window, horizon=1, max_m=6, max_lag=max_lag,
            beta=beta, k=k_analogue, criterion='crps',
        )
        rows.append(dict(
            task=task_name, method='method1_crps_1se', selected=f"({m1['m']}, {m1['tau']})",
            lags=str(m1['lags']), pers_qlike=pers_q, score_qlike=m1['score_qlike'],
            delta_vs_pers=m1['score_qlike'] - pers_q, score_crps=m1['score_crps'],
            abstain=False, note=f"raw_min={m1['raw_min']}",
        ))

        # Method 2A: Non-uniform Forward Analogue CV + Backward Pruning
        m2a = method2.select_nonuniform_2a(
            series, origins, y, fit_idx, score_idx,
            window=window, horizon=1, max_m=6, max_lag=max_lag,
            beta=beta, k=k_analogue, criterion='crps',
        )
        rows.append(dict(
            task=task_name, method='method2a_nonuniform_cv', selected=f"m={m2a['m']}",
            lags=str(m2a['lags']), pers_qlike=pers_q, score_qlike=m2a['score_qlike'],
            delta_vs_pers=m2a['score_qlike'] - pers_q, score_crps=m2a['score_crps'],
            abstain=False, note='',
        ))

        # Method 2B: Non-uniform Target-Free KSG Conditional MI
        m2b = method2.select_nonuniform_2b_cmi(
            series, origins, y, fit_idx, score_idx,
            window=window, horizon=1, max_m=6, max_lag=max_lag,
            beta=beta, k_eval=k_analogue, seed=seed,
        )
        rows.append(dict(
            task=task_name, method='method2b_ksg_cmi', selected=f"m={m2b['m']}",
            lags=str(m2b['lags']), pers_qlike=pers_q, score_qlike=m2b['score_qlike'],
            delta_vs_pers=m2b['score_qlike'] - pers_q, score_crps=m2b['score_crps'],
            abstain=False, note='',
        ))

        # Method 3B: Contiguous-IAAFT Nonlinear Geometry Probe
        ok_all = np.ones(len(series), dtype=bool)
        m3b = method3.select_method3b_iaaft(
            series, ok_all, origins[fit_idx], window=window,
            max_m=5, max_lag=max_lag, max_tau=7, beta=beta, n_surr=19, stride=None, seed=seed,
        )
        ev_3b = method1.evaluate_lags_oos(
            P, origins, y, fit_idx, score_idx, m3b['lags'],
            k=k_analogue, theiler_excl=theiler_excl, window=window, max_lag_cap=span_cap,
        )
        rows.append(dict(
            task=task_name, method='method3b_iaaft_probe', selected=f"({m3b['m']}, {m3b['tau']})",
            lags=str(m3b['lags']), pers_qlike=pers_q, score_qlike=ev_3b['score_qlike'],
            delta_vs_pers=ev_3b['score_qlike'] - pers_q, score_crps=ev_3b['score_crps'],
            abstain=m3b['abstain'], note=f"t_iaaft={m3b['iaaft_t_stat']:.2f}",
        ))

    return pd.DataFrame(rows)


def run_step2_method1_rv5(
    data_dir: Path,
    symbols: tuple[str, ...] = tuple(data.SYMBOLS),
    window: int = 126,
    max_lag: int = 22,
    horizon: int = 1,
    beta: float | str = 'log_euc',
    k_analogue: int = 25,
) -> pd.DataFrame:
    """Step 2: Sequential Method 1 evaluation across the 8 European indices x 3 dev folds (2003-2014)."""
    panel = data.load_panel(Path(data_dir), mode='dev')
    rows = []

    for sym in symbols:
        fr = panel.loc[sym]
        rv_raw = fr['rv5'].to_numpy(float)
        mkt = data.market_windows(fr, window=window, horizon=horizon)
        folds = data.expanding_folds(mkt, mode='dev', purge_windows=True)
        pers_log = np.log(mkt['win'][:, -1])
        origins = mkt['origins']
        y = mkt['y']

        span_cap = min(max_lag, int(window * 0.25))
        theiler_excl = max(horizon, span_cap + 1)

        for fold_name, fit_idx, score_idx in folds:
            pers_q = _pers_qlike(y[score_idx], pers_log[score_idx])
            har_lp = data.fit_har_log_pred(mkt['har_x'], y, fit_idx)
            har_q = _pers_qlike(y[score_idx], har_lp[score_idx])

            med_fit = float(np.median(rv_raw[origins[fit_idx]]))
            P = common.pairwise_lag0(rv_raw, beta=beta, scale=med_fit)

            # Fixed (4, 1) analogue baseline
            ev_fix = method1.evaluate_lags_oos(
                P, origins, y, fit_idx, score_idx, (0, 1, 2, 3),
                k=k_analogue, theiler_excl=theiler_excl, window=window, max_lag_cap=span_cap,
            )
            rows.append(dict(
                symbol=sym, fold=fold_name, n=len(score_idx), arm='fixed_4_1_analogue',
                m=4, tau=1, lags='(0, 1, 2, 3)',
                qlike=ev_fix['score_qlike'], crps=ev_fix['score_crps'],
                pers_qlike=pers_q, delta_vs_pers=ev_fix['score_qlike'] - pers_q,
                har_ref_qlike=har_q,
            ))

            # Classical AMI + FNN analogue baseline
            m_ami, tau_ami, ami_lags = diff_sel.select_ami_fnn(mkt['win'][fit_idx, -1], max_lag=max_lag)
            ev_ami = method1.evaluate_lags_oos(
                P, origins, y, fit_idx, score_idx, ami_lags,
                k=k_analogue, theiler_excl=theiler_excl, window=window, max_lag_cap=span_cap,
            )
            rows.append(dict(
                symbol=sym, fold=fold_name, n=len(score_idx), arm='ami_fnn_analogue',
                m=m_ami, tau=tau_ami, lags=str(ami_lags),
                qlike=ev_ami['score_qlike'], crps=ev_ami['score_crps'],
                pers_qlike=pers_q, delta_vs_pers=ev_ami['score_qlike'] - pers_q,
                har_ref_qlike=har_q,
            ))

            # Method 1 (CRPS + 1-SE) and Method 1 (QLIKE + 1-SE)
            for crit in ('crps', 'qlike'):
                res = method1.fit_select_method1(
                    rv_raw, origins, y, fit_idx, score_idx,
                    window=window, horizon=horizon, max_m=6, max_lag=max_lag,
                    beta=beta, k=k_analogue, criterion=crit,
                )
                rows.append(dict(
                    symbol=sym, fold=fold_name, n=len(score_idx), arm=f'method1_{crit}_1se',
                    m=res['m'], tau=res['tau'], lags=str(res['lags']),
                    qlike=res['score_qlike'], crps=res['score_crps'],
                    pers_qlike=pers_q, delta_vs_pers=res['score_qlike'] - pers_q,
                    har_ref_qlike=har_q,
                ))

    return pd.DataFrame(rows)


def run_step3_method2_rv5(
    data_dir: Path,
    symbols: tuple[str, ...] = tuple(data.SYMBOLS),
    window: int = 126,
    max_lag: int = 22,
    horizon: int = 1,
    beta: float | str = 'log_euc',
    k_analogue: int = 25,
    seed: int = 42,
) -> pd.DataFrame:
    """Step 3: Sequential Method 2 (2A Analogue CV & 2B KSG CMI) evaluation across 8 European indices."""
    panel = data.load_panel(Path(data_dir), mode='dev')
    rows = []

    for sym in symbols:
        fr = panel.loc[sym]
        rv_raw = fr['rv5'].to_numpy(float)
        mkt = data.market_windows(fr, window=window, horizon=horizon)
        folds = data.expanding_folds(mkt, mode='dev', purge_windows=True)
        pers_log = np.log(mkt['win'][:, -1])
        origins = mkt['origins']
        y = mkt['y']

        for fold_name, fit_idx, score_idx in folds:
            pers_q = _pers_qlike(y[score_idx], pers_log[score_idx])
            har_lp = data.fit_har_log_pred(mkt['har_x'], y, fit_idx)
            har_q = _pers_qlike(y[score_idx], har_lp[score_idx])

            for crit in ('crps', 'qlike'):
                res_2a = method2.select_nonuniform_2a(
                    rv_raw, origins, y, fit_idx, score_idx,
                    window=window, horizon=horizon, max_m=6, max_lag=max_lag,
                    beta=beta, k=k_analogue, criterion=crit,
                )
                rows.append(dict(
                    symbol=sym, fold=fold_name, n=len(score_idx), arm=f'method2a_{crit}',
                    m=res_2a['m'], max_lag_sel=res_2a['max_lag_selected'], lags=str(res_2a['lags']),
                    qlike=res_2a['score_qlike'], crps=res_2a['score_crps'],
                    pers_qlike=pers_q, delta_vs_pers=res_2a['score_qlike'] - pers_q,
                    har_ref_qlike=har_q,
                ))

            res_2b = method2.select_nonuniform_2b_cmi(
                rv_raw, origins, y, fit_idx, score_idx,
                window=window, horizon=horizon, max_m=6, max_lag=max_lag,
                beta=beta, k_eval=k_analogue, seed=seed,
            )
            rows.append(dict(
                symbol=sym, fold=fold_name, n=len(score_idx), arm='method2b_ksg_cmi',
                m=res_2b['m'], max_lag_sel=res_2b['max_lag_selected'], lags=str(res_2b['lags']),
                qlike=res_2b['score_qlike'], crps=res_2b['score_crps'],
                pers_qlike=pers_q, delta_vs_pers=res_2b['score_qlike'] - pers_q,
                har_ref_qlike=har_q,
            ))

    return pd.DataFrame(rows)


def run_step4_method3_rv5(
    data_dir: Path,
    symbols: tuple[str, ...] = tuple(data.SYMBOLS),
    window: int = 126,
    max_lag: int = 22,
    max_tau: int = 7,
    horizon: int = 1,
    beta: float | str = 'log_euc',
    rule: str = 'FAN',
    k_rqa: int = 6,
    theiler: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 4: Sequential Method 3A (shuffled-controlled Ridge) & 3B (contiguous-IAAFT probe) on European rv5."""
    panel = data.load_panel(Path(data_dir), mode='dev')
    candidates = common.uniform_grid(window=window, max_m=5, max_lag=max_lag, max_tau=max_tau, max_span_frac=0.25)
    rows_3a, rows_3b = [], []

    for sym in symbols:
        fr = panel.loc[sym]
        rv_raw = fr['rv5'].to_numpy(float)
        ok_mask = fr['regular_session'].astype(bool).to_numpy() & np.isfinite(rv_raw) & (rv_raw > 0)
        mkt = data.market_windows(fr, window=window, horizon=horizon)
        folds = data.expanding_folds(mkt, mode='dev', purge_windows=True)

        stride_3a = 8
        fit_union = np.unique(np.concatenate([fit_i[::stride_3a] for _, fit_i, _ in folds]))
        cache_3a = method3.precompute_market_rqa_3a(
            mkt['win'], candidates, fit_union_idx=fit_union,
            beta=beta, rule=rule, k=k_rqa, theiler=theiler, n_shuffles=4, seed=seed,
        )

        for fold_name, fit_idx, score_idx in folds:
            for tmode in ('har_resid', 'har_abs_err'):
                r3a = method3.select_method3a_ridge(
                    mkt['win'], mkt['har_x'], mkt['y'], fit_idx, score_idx,
                    target_mode=tmode, window=window, horizon=horizon,
                    max_m=5, max_lag=max_lag, max_tau=max_tau,
                    beta=beta, rule=rule, k=k_rqa, theiler=theiler,
                    n_shuffles=4, stride=stride_3a, precomputed=cache_3a, seed=seed,
                )
                rows_3a.append(dict(
                    symbol=sym, fold=fold_name, target_mode=tmode,
                    m=r3a['m'], tau=r3a['tau'], raw_min=str(r3a['raw_min']),
                    fit_order_gain=r3a['fit_order_gain'],
                    ci95_low=r3a['ci95_low'], ci95_high=r3a['ci95_high'],
                    abstain=r3a['abstain'],
                    score_base_mse=r3a['score_base_mse'],
                    score_rqa_mse=r3a['score_rqa_mse'],
                    score_delta_mse=r3a['score_delta_mse'],
                ))

            r3b = method3.select_method3b_iaaft(
                rv_raw, ok_mask, mkt['origins'][fit_idx],
                window=window, max_m=5, max_lag=max_lag, max_tau=max_tau,
                beta=beta, rule=rule, k=k_rqa, theiler=theiler,
                n_surr=19, stride=None, seed=seed,
            )
            rows_3b.append(dict(
                symbol=sym, fold=fold_name,
                m=r3b['m'], tau=r3b['tau'], raw_max_t=str(r3b['raw_min']),
                iaaft_t_stat=r3b['iaaft_t_stat'], max_t_stat=r3b['max_t_stat'],
                oof_win_rate=r3b['oof_win_rate'], abstain=r3b['abstain'],
            ))

    return pd.DataFrame(rows_3a), pd.DataFrame(rows_3b)
