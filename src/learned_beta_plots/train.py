"""Training loop and 2 × 3 factorial runner for Differentiable β-RPs.

Arms:
  Memory   : fixed_W (use_decay=False) vs decay_B (use_decay=True)
  Geometry : raw | euc_rp (β=2 fixed) | beta_rp (learned β, lags, ε)
"""
import numpy as np
import pandas as pd
import torch

from learned_beta_plots import data
from learned_beta_plots.layer import DifferentiableBetaRP
from learned_beta_plots.models import DiffRPHARNet, RawHARNet, qlike_loss


def build_arm(
    geometry: str,
    use_decay: bool,
    window: int = 126,
    max_lag: int = 22,
    n_channels: int = 1,
    beta_init: float | tuple[float, ...] = 1.5,
    learn_lags: bool = True,
    lag_init: str = 'fixed',
    fixed_lags: tuple[int, ...] = (0, 1, 2, 3),
    half_life_init: float = 30.0,
    temperature: float = 0.35,
    ste: bool = False,
    hidden: int = 16,
) -> torch.nn.Module:
    if geometry == 'raw':
        return RawHARNet(window=window, hidden=hidden, use_decay=use_decay, half_life_init=half_life_init)
    if geometry == 'euc_rp':
        rp = DifferentiableBetaRP(
            window=window, max_lag=max_lag, n_channels=1,
            beta_init=2.0, learn_beta=False, learn_lags=learn_lags,
            lag_init=lag_init, fixed_lags=fixed_lags, half_life_init=half_life_init,
            temperature=temperature, ste=ste, use_decay=use_decay,
        )
        return DiffRPHARNet(rp, hidden=hidden)
    if geometry == 'beta_rp':
        rp = DifferentiableBetaRP(
            window=window, max_lag=max_lag, n_channels=n_channels,
            beta_init=beta_init, learn_beta=True, learn_lags=learn_lags,
            lag_init=lag_init, fixed_lags=fixed_lags, half_life_init=half_life_init,
            temperature=temperature, ste=ste, use_decay=use_decay,
        )
        return DiffRPHARNet(rp, hidden=hidden)
    raise ValueError(f'Unknown geometry: {geometry}')


def fit_fold(
    model: torch.nn.Module,
    win: np.ndarray,
    y: np.ndarray,
    har_log_pred: np.ndarray,
    fit_idx: np.ndarray,
    score_idx: np.ndarray,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    rp_lr: float = 5e-3,
    lag_entropy_weight: float = 0.0,
    cosine_schedule: bool = False,
    record_history: bool = False,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Train one arm on `fit_idx` with QLIKE loss and return forecasts + learned RP parameters."""
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    model = model.to(dev)
    win_t = torch.tensor(win, dtype=torch.float32, device=dev)
    y_t = torch.tensor(y, dtype=torch.float32, device=dev)
    har_t = torch.tensor(har_log_pred, dtype=torch.float32, device=dev)

    # Separate higher LR for the few scalar geometry parameters (β, ε, α, half_life)
    rp_params, net_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('rp.') or name == 'hl_logit':
            rp_params.append(p)
        else:
            net_params.append(p)
    groups = [{'params': net_params, 'lr': lr}]
    if rp_params:
        groups.append({'params': rp_params, 'lr': rp_lr})
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1)) if cosine_schedule else None
    history = []

    fit_t = torch.as_tensor(fit_idx, dtype=torch.long)
    for ep in range(epochs):
        model.train()
        perm = fit_t[torch.randperm(len(fit_t), generator=gen)]
        ep_loss, n_batches = 0.0, 0
        for batch in perm.split(batch_size):
            b = batch.to(dev)
            opt.zero_grad(set_to_none=True)
            pred = model(win_t[b], har_t[b])
            loss = qlike_loss(pred, y_t[b])
            if lag_entropy_weight > 0.0 and hasattr(model, 'rp') and model.rp.learn_lags:
                loss = loss + lag_entropy_weight * model.rp.lag_entropy_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.detach())
            n_batches += 1
        if sched is not None:
            sched.step()
        if record_history:
            snap = model.rp.summary() if hasattr(model, 'rp') else model.summary()
            history.append(dict(epoch=ep + 1, train_qlike=ep_loss / max(n_batches, 1), **snap))

    model.eval()
    preds, rr_vals = [], []
    with torch.inference_mode():
        for chunk in torch.as_tensor(score_idx, dtype=torch.long).split(512):
            c = chunk.to(dev)
            preds.append(model(win_t[c], har_t[c]).cpu().numpy())
            if hasattr(model, 'rp'):
                rp_out, rp_mask = model.rp(win_t[c])
                w_off = rp_mask * model.rp.offdiag[None, None, :, :]
                # Mean soft recurrence rate (normalized by mask so fixed_W and decay_B are comparable)
                rr_vals.append(((rp_out * model.rp.offdiag[None, None, :, :]).sum(dim=(-2, -1))
                                / w_off.sum(dim=(-2, -1)).clamp_min(1e-8)).mean(0).cpu().numpy())
    log_f = np.concatenate(preds)
    f = np.exp(log_f)
    har_f = np.exp(har_log_pred[score_idx])
    y_sc = y[score_idx]

    def _qlike(a, b):
        r = a / b
        return r - np.log(r) - 1.0

    q_model = _qlike(y_sc, f)
    q_har = _qlike(y_sc, har_f)
    learned = model.rp.summary() if hasattr(model, 'rp') else model.summary()
    if rr_vals:
        learned['soft_rr'] = np.mean(rr_vals, axis=0).tolist()
    out = dict(
        forecast=f,
        har_forecast=har_f,
        qlike_daily=q_model,
        har_qlike_daily=q_har,
        qlike=float(q_model.mean()),
        har_qlike=float(q_har.mean()),
        delta_qlike=float((q_model - q_har).mean()),
        learned=learned,
    )
    if record_history:
        out['history'] = history
    return out


def run_factorial(
    data_dir,
    mode: str = 'dev',
    symbols: tuple[str, ...] = tuple(data.SYMBOLS),
    window: int = 126,
    max_lag: int = 22,
    horizon: int = 1,
    n_channels: int = 1,
    beta_init: float | tuple[float, ...] = 0.5,
    epochs: int = 20,
    batch_size: int = 128,
    seed: int = 42,
    device: str | None = None,
    return_daily: bool = False,
):
    """Run the matched 2 × 3 factorial ({fixed_W, decay_B} × {raw, euc_rp, beta_rp})."""
    panel = data.load_panel(data_dir, mode=mode)
    rows, daily_frames, traces = [], [], []
    for sym in symbols:
        mkt = data.market_windows(panel.loc[sym], window=window, horizon=horizon)
        folds = data.expanding_folds(mkt, mode=mode, purge_windows=True)
        for fold_name, fit_idx, score_idx in folds:
            har_lp = data.fit_har_log_pred(mkt['har_x'], mkt['y'], fit_idx)
            dates_sc = mkt['dates'][score_idx]
            y_sc = mkt['y'][score_idx]
            for use_decay in (False, True):
                mem = 'decay_B' if use_decay else 'fixed_W'
                for geom in ('raw', 'euc_rp', 'beta_rp'):
                    torch.manual_seed(seed)
                    model = build_arm(
                        geom, use_decay=use_decay, window=window, max_lag=max_lag,
                        n_channels=n_channels, beta_init=beta_init,
                    )
                    res = fit_fold(
                        model, mkt['win'], mkt['y'], har_lp, fit_idx, score_idx,
                        epochs=epochs, batch_size=batch_size, seed=seed, device=device,
                    )
                    rows.append(dict(
                        symbol=sym, fold=fold_name, memory=mem, geometry=geom,
                        n=len(score_idx), qlike=res['qlike'],
                        har_qlike=res['har_qlike'], delta_qlike=res['delta_qlike'],
                    ))
                    traces.append(dict(symbol=sym, fold=fold_name, memory=mem, geometry=geom, **res['learned']))
                    if return_daily:
                        daily_frames.append(pd.DataFrame(dict(
                            symbol=sym, fold=fold_name, memory=mem, geometry=geom,
                            date=dates_sc, y=y_sc, forecast=res['forecast'],
                            har_forecast=res['har_forecast'],
                            qlike=res['qlike_daily'], har_qlike=res['har_qlike_daily'],
                            delta_qlike=res['qlike_daily'] - res['har_qlike_daily'],
                        )))
    fold_df = pd.DataFrame(rows)
    if return_daily:
        return fold_df, pd.concat(daily_frames, ignore_index=True), traces
    return fold_df, traces
