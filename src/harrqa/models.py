"""Expanding-window least squares on log targets, refit every REFIT_EVERY origins, scored in levels."""
import numpy as np

from harrqa import data


def qlike(actual, forecast):
    r = actual / forecast
    return r - np.log(r) - 1


def forecast(X, extra, y, blocks):
    """X: baseline design (with intercept); extra: further regressors (standardised on each fit sample) or None;
    y: level target. Level forecast exp(fit + s^2/2), s^2 the training residual variance.
    Returns (score indices, level forecasts)."""
    ly = np.log(y)
    idx, out = [], []
    for fit, score in blocks:
        Z = X
        if extra is not None:
            mu, sd = extra[fit].mean(0), extra[fit].std(0)
            Z = np.column_stack([X, (extra - mu) / np.where(sd > 0, sd, 1)])
        coef = np.linalg.lstsq(Z[fit], ly[fit], rcond=None)[0]
        s2 = (ly[fit] - Z[fit] @ coef).var()
        idx.append(score)
        out.append(np.exp(Z[score] @ coef + s2 / 2))
    return np.concatenate(idx), np.concatenate(out)


def losses(y, f):
    return dict(qlike=qlike(y, f), mse=(y - f) ** 2 * 1e8)    # MSE in (1e-4)^2 units of rv5 for readability
