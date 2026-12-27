"""Distance/divergence matrices and thresholded recurrence plots."""
import numpy as np
import pandas as pd

from recplay.embedding import embed


def euclidean_distances(states: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances between the rows of a 2-D state array."""
    return np.sqrt(((states[:, None, :] - states[None, :, :]) ** 2).sum(axis=-1))


def recurrence(series: pd.Series, m: int, tau: int, rr: float):
    """Euclidean RP of a z-scored, delay-embedded series.

    ε is the rr-quantile of the off-diagonal distances, so the recurrence rate is about rr
    (ties at ε can push it above). Returns (D, R, eps, dates); each state is dated by its latest sample.
    """
    x = series.to_numpy(dtype=float)
    D = euclidean_distances(embed((x - x.mean()) / x.std(), m, tau))
    eps = np.quantile(D[np.triu_indices(len(D), k=1)], rr)
    return D, D <= eps, eps, series.index[(m - 1) * tau :]


def rate_epsilon(d: np.ndarray, rr: float, theiler: int = 1) -> float:
    """ε at which the recurrence rate over cells with |i - j| >= theiler is about rr.

    A symmetric matrix holds every value twice, so its upper triangle is enough. Otherwise d(i, j) and d(j, i)
    are different values and both triangles count.
    """
    cells = d[np.triu_indices(len(d), theiler)]
    if not np.array_equal(d, d.T):
        cells = np.concatenate([cells, d.T[np.triu_indices(len(d), theiler)]])
    return float(np.quantile(cells, rr))


def threshold_by_rate(d: np.ndarray, rr: float, theiler: int = 1) -> np.ndarray:
    """RP from a distance or divergence matrix, with the main diagonal and the Theiler band set to False.

    ε is chosen so the recurrence rate over cells with |i - j| >= theiler equals rr. The matrix may be asymmetric.
    """
    n = len(d)
    band = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]) < theiler
    eps = rate_epsilon(d, rr, theiler)
    R = d <= eps
    R[band] = False
    return R


def recurrence_matrix(states: np.ndarray, rr: float, theiler: int = 1) -> np.ndarray:
    """Euclidean RP of given states with the main diagonal and the Theiler band set to False.

    ε is chosen so the recurrence rate over pairs with |i - j| >= theiler equals rr.
    """
    return threshold_by_rate(euclidean_distances(states), rr, theiler)


def joint_matrix(state_list, rr: float, theiler: int = 1) -> np.ndarray:
    """Joint RP: the AND of each system's own recurrence_matrix, each thresholded separately."""
    R = recurrence_matrix(state_list[0], rr, theiler)
    for states in state_list[1:]:
        R = R & recurrence_matrix(states, rr, theiler)
    return R


def _check_beta_input(states: np.ndarray, beta: float) -> np.ndarray:
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or not np.isfinite(states).all() or np.any(states <= 0):
        raise ValueError("β-divergence states must be a finite, strictly positive 2D array")
    if not np.isfinite(beta):
        raise ValueError("β must be finite")
    return states


def beta_matrix(states: np.ndarray, beta: float) -> np.ndarray:
    """β-divergence between every pair of states: D[i, j] = d_β(state i | state j), summed over coordinates.

    The row is the first argument and the column the second, as in Deckert et al. (2025). For one coordinate:
    x/y - ln(x/y) - 1 at β = 0, x ln(x/y) - x + y at β = 1, and
    (x^β + (β - 1) y^β - β x y^(β-1)) / (β(β - 1)) otherwise.
    D is asymmetric except at β = 2, where it is half the squared Euclidean distance.
    """
    states = _check_beta_input(states, beta)
    x, y = states[:, None, :], states[None, :, :]
    if beta == 2:
        return 0.5 * ((x - y) ** 2).sum(axis=-1)
    # Written as y^β φ(x / y), which is exactly 0 for equal states.
    r = x / y
    if beta == 0:
        divergence = r - np.log(r) - 1
    elif beta == 1:
        divergence = y * (r * np.log(r) - r + 1)
    else:
        divergence = y**beta * (r**beta - 1 - beta * (r - 1)) / (beta * (beta - 1))
    divergence = np.maximum(divergence, 0).sum(axis=-1)  # rounding can give about -1e-16
    if not np.isfinite(divergence).all():
        raise ValueError("β-divergence overflow; check the input scale")
    return divergence


def symmetric_beta_matrix(states: np.ndarray, beta: float) -> np.ndarray:
    """Average of the two directions, (d_β(x | y) + d_β(y | x)) / 2. Only for reproducing results made before
    2026-12-27; use beta_matrix for new work.

    S_β(x, y) = (x - y)(x^(β-1) - y^(β-1)) / (2(β - 1)) for any real β ≠ 1, and (x - y)(ln x - ln y) / 2 at β = 1.
    """
    states = _check_beta_input(states, beta)
    transformed = np.log(states) if beta == 1 else states ** (beta - 1) / (beta - 1)
    divergence = 0.5 * (
        (states[:, None, :] - states[None, :, :])
        * (transformed[:, None, :] - transformed[None, :, :])
    ).sum(axis=-1)
    if not np.isfinite(divergence).all():
        raise ValueError("β-divergence overflow; check the input scale")
    return divergence


def beta_recurrence(series: pd.Series, beta: float, m: int, tau: int, rr: float):
    """β-divergence RP of a percentage-valued series encoded as exp(v / 100) > 0.

    For log returns in percent this is the gross return. R[i, j] compares state i with state j in that order
    (see beta_matrix), so R is asymmetric unless β = 2. Returns (R, eps, dates).
    """
    positive = np.exp(series.to_numpy(dtype=float) / 100)
    if m < 1 or tau < 1 or len(positive) - (m - 1) * tau < 2:
        raise ValueError("Embedding requires positive m, tau and at least two states")
    states = embed(positive, m, tau)
    divergence = beta_matrix(states, beta)
    eps = rate_epsilon(divergence, rr)
    return divergence <= eps, eps, series.index[(m - 1) * tau :]
