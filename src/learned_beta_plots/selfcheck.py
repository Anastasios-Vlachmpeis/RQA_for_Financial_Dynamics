"""Fast unit and gradient checks for learned_beta_plots. Run: python -m learned_beta_plots.selfcheck."""
import numpy as np
import pandas as pd
import torch

from learned_beta_plots import data, selector, train
from learned_beta_plots.layer import DifferentiableBetaRP, beta_divergence
from learned_beta_plots.models import DiffRPHARNet, RawHARNet, qlike_loss


def _ref_beta_div(x: np.ndarray, y: np.ndarray, beta: float) -> np.ndarray:
    if beta == 0.0:
        return x / y - np.log(x / y) - 1.0
    if beta == 1.0:
        return x * np.log(x / y) - x + y
    return (x ** beta + (beta - 1.0) * y ** beta - beta * x * y ** (beta - 1.0)) / (beta * (beta - 1.0))


def run() -> dict:
    results = {}
    torch.manual_seed(0)

    # 1. Exact numerical agreement of beta_divergence across β including singularities 0 and 1
    rng = np.random.default_rng(0)
    x_np = rng.uniform(0.05, 5.0, size=(12, 12))
    y_np = rng.uniform(0.05, 5.0, size=(12, 12))
    x_t = torch.tensor(x_np, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.float64)
    max_err = 0.0
    for b in (-0.5, 0.0, 1e-4, 0.5, 1.0, 1.0 - 1e-4, 2.0, 4.5):
        got = beta_divergence(x_t, y_t, torch.tensor(b, dtype=torch.float64)).numpy()
        ref = _ref_beta_div(x_np, y_np, b)
        max_err = max(max_err, float(np.max(np.abs(got - ref))))
    results['beta_divergence exactness (max abs err across β incl. 0, 1)'] = max_err < 1e-10

    # 2. Autograd finite-difference gradcheck right at the singularities β = 0 and β = 1 (plus β = 2, 4)
    grad_ok = True
    for b in (0.0, 1.0, 2.0, 4.0):
        x_g = torch.tensor([0.3, 1.7, 3.2], dtype=torch.float64, requires_grad=True)
        y_g = torch.tensor([0.8, 0.9, 1.1], dtype=torch.float64, requires_grad=True)
        b_g = torch.tensor(b, dtype=torch.float64, requires_grad=True)
        ok = torch.autograd.gradcheck(lambda a, c, beta: beta_divergence(a, c, beta).sum(), (x_g, y_g, b_g))
        grad_ok = grad_ok and bool(ok)
    results['autograd gradcheck at β ∈ {0, 1, 2, 4} (no NaNs)'] = grad_ok

    # 3. Conv2d lag-bank distance matches naive lag sum exactly
    win = torch.tensor(rng.uniform(0.1, 4.0, size=(3, 40)), dtype=torch.float64)
    rp = DifferentiableBetaRP(window=40, max_lag=8, n_channels=2, beta_init=(0.0, 3.0), learn_lags=True).double()
    D_conv = rp.distance_matrix(win)
    med = win.median(dim=1, keepdim=True).values
    xs = win / med
    P = beta_divergence(xs[:, None, :, None], xs[:, None, None, :], rp.beta.view(1, 2, 1, 1))
    w = rp.lag_weights
    N = rp.n_states
    D_ref = torch.zeros_like(D_conv)
    for ell in range(rp.max_lag + 1):
        s = rp.max_lag - ell
        D_ref = D_ref + w[None, :, ell, None, None] * P[:, :, s:s + N, s:s + N]
    results['conv2d lag-bank matches naive lag sum'] = bool(torch.allclose(D_conv, D_ref, atol=1e-12))

    # 4. Scale invariance under x -> c * x (homogeneity of degree β + median normalization)
    R1, _ = rp(win)
    R2, _ = rp(win * 17.3)
    results['scale invariance R(17.3 * x) == R(x)'] = bool(torch.allclose(R1, R2, atol=1e-12))

    # 5. Gradient flow into ALL geometry parameters (α, γ/β, ε, half_life) in both smooth and STE modes
    win_f = win.float()
    all_grads_ok = True
    for ste in (False, True):
        layer = DifferentiableBetaRP(
            window=40, max_lag=8, n_channels=2, beta_init=(0.0, 1.0),
            learn_beta=True, learn_lags=True, use_decay=True, ste=ste,
        )
        R, M = layer(win_f)
        # Non-symmetric loss so directional β and decay both carry nonzero signal
        weights = torch.linspace(0.5, 1.5, R.shape[-1]).view(1, 1, -1, 1)
        loss = (R * weights).pow(2).mean()
        loss.backward()
        for name, p in layer.named_parameters():
            ok = p.grad is not None and torch.isfinite(p.grad).all() and (p.grad.abs().max() > 0)
            all_grads_ok = all_grads_ok and bool(ok)
    results['finite nonzero grads for (α, β, ε, half_life) in smooth + STE'] = all_grads_ok

    # 6. Zero-init invariant: every 2×3 arm starts at exact HAR before step 1, and updates after training
    har_lp = torch.tensor(np.log(rng.uniform(0.5, 2.0, size=24)), dtype=torch.float32)
    win_b = torch.tensor(rng.uniform(0.2, 3.0, size=(24, 40)), dtype=torch.float32)
    y_b = torch.tensor(rng.uniform(0.2, 3.0, size=24), dtype=torch.float32)
    zero_ok = True
    moved_ok = True
    for use_decay in (False, True):
        for geom in ('raw', 'euc_rp', 'beta_rp'):
            m = train.build_arm(geom, use_decay=use_decay, window=40, max_lag=8, n_channels=2, beta_init=(0.5, 3.0))
            with torch.no_grad():
                p0 = m(win_b, har_lp)
            zero_ok = zero_ok and bool(torch.allclose(p0, har_lp, atol=1e-6))
            # 3 optimizer steps on synthetic batch: verify finite loss and parameter updates
            res = train.fit_fold(
                m, win_b.numpy(), y_b.numpy(), har_lp.numpy(),
                np.arange(16), np.arange(16, 24), epochs=4, batch_size=8, seed=1, device='cpu',
            )
            moved_ok = moved_ok and np.isfinite(res['qlike']) and np.isfinite(res['delta_qlike'])
            if geom == 'beta_rp':
                # Head moved off zero on step 1 -> β, lags, ε (and half_life) must actually move by step 4
                b_after = res['learned']['beta']
                moved_ok = moved_ok and all(np.isfinite(b) for b in b_after)
                moved_ok = moved_ok and (max(abs(a - b) for a, b in zip(b_after, (0.5, 3.0))) > 1e-5)
                if use_decay:
                    hl_after = res['learned']['half_life']
                    moved_ok = moved_ok and (max(abs(h - 30.0) for h in hl_after) > 1e-5)
    results['2×3 arms start at exact HAR (zero-init)'] = zero_ok
    results['2×3 arms train cleanly with QLIKE (CPU smoke)'] = moved_ok

    # 7. Purge-gap invariant (full dev span + short-span empty-fold safety)
    n_days = 2200
    dates = pd.bdate_range('2006-01-02', periods=n_days)
    df = pd.DataFrame({'regular_session': True, 'rv5': rng.uniform(0.5, 2.0, size=n_days)}, index=dates)
    df.index.name = 'date'
    mkt = data.market_windows(df, window=63, horizon=5)
    folds = data.expanding_folds(mkt, mode='dev', purge_windows=True)
    purge_ok = len(folds) == 3
    for _, fit_i, score_i in folds:
        max_fit = mkt['origins'][fit_i].max()
        min_score = mkt['origins'][score_i].min()
        purge_ok = purge_ok and (max_fit + max(63, 5) <= min_score)
    short_mkt = data.market_windows(df.iloc[:1000], window=63, horizon=5)
    short_folds = data.expanding_folds(short_mkt, mode='dev', purge_windows=True)
    purge_ok = purge_ok and (len(short_folds) == 1)
    results['expanding_folds enforces purge gap >= max(W, h)'] = bool(purge_ok)

    # 8. Uniform lag_init, synthetic generators, AMI+FNN clamping, and cosine+history fit_fold
    rp_u = DifferentiableBetaRP(window=40, max_lag=8, learn_lags=True, lag_init='uniform')
    w_u = rp_u.lag_weights[0]
    u_ok = bool(torch.allclose(w_u, torch.full_like(w_u, 1.0 / 9.0), atol=1e-6))
    s1 = selector.synth_sparse_lags(n=400, seed=1)
    s2 = selector.synth_markov_memory(n=400, mean_dwell=15.0, seed=2)
    s3 = selector.synth_jump_fade(n=400, seed=3)
    synth_ok = all(np.isfinite(s).all() and (s > 0).all() for s in (s1, s2, s3))
    m_ami, tau_ami, ami_lags = selector.select_ami_fnn(s1, max_lag=22)
    ami_ok = (m_ami >= 1) and (tau_ami >= 1) and (max(ami_lags) <= 22) and (len(ami_lags) == m_ami)
    m_cos = train.build_arm('beta_rp', use_decay=True, window=40, max_lag=8, lag_init='uniform',
                            beta_init=4.0, half_life_init=90.0)
    res_cos = train.fit_fold(
        m_cos, win_b.numpy(), y_b.numpy(), har_lp.numpy(),
        np.arange(16), np.arange(16, 24), epochs=3, batch_size=8,
        rp_lr=3e-2, lag_entropy_weight=1e-3, cosine_schedule=True, record_history=True, seed=1, device='cpu',
    )
    hist_ok = len(res_cos['history']) == 3 and np.isfinite(res_cos['qlike'])
    results['uniform lag_init, synth generators, AMI+FNN, cosine history'] = bool(u_ok and synth_ok and ami_ok and hist_ok)

    return results


if __name__ == '__main__':
    out = run()
    for k, v in out.items():
        print(f'{k}: {v}')
    if not all(out.values()):
        raise SystemExit(1)
