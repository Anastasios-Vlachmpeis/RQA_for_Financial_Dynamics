"""Checks of the β-divergence plots and of RQA on asymmetric plots. Run: python -m recplay.selfcheck (src on the path)."""
import numpy as np

from recplay.embedding import embed
from recplay.recurrence import beta_matrix, euclidean_distances, symmetric_beta_matrix, threshold_by_rate
from recplay.rqa import line_lengths, rqa

BETAS = (-1, 0, 0.5, 1, 1.5, 2, 3, 5)


def _divergence(x, y, beta):
    """The papers' formula for one pair of numbers."""
    if beta == 0:
        return x / y - np.log(x / y) - 1
    if beta == 1:
        return x * np.log(x / y) - x + y
    return (x**beta + (beta - 1) * y**beta - beta * x * y ** (beta - 1)) / (beta * (beta - 1))


def run() -> dict:
    s = embed(np.exp(np.random.default_rng(0).normal(size=63)), 4, 1)
    n = len(s)
    off = ~np.eye(n, dtype=bool)
    D = {b: beta_matrix(s, b) for b in BETAS}
    out = {}
    out["D[i, j] = d(state i | state j), pair by pair"] = all(
        np.allclose(D[b], [[sum(_divergence(x, y, b) for x, y in zip(p, q)) for q in s] for p in s]) for b in BETAS)
    out["1 against 4 at β = 1 gives 1.61, 4 against 1 gives 2.55"] = np.allclose(
        beta_matrix(np.array([[1.0], [4.0]]), 1), [[0, 3 - np.log(4)], [4 * np.log(4) - 3, 0]])
    out["asymmetric for every β except 2"] = all(np.array_equal(D[b], D[b].T) == (b == 2) for b in BETAS)
    out["β = 2 is half the squared Euclidean distance"] = np.allclose(D[2], euclidean_distances(s) ** 2 / 2)
    out["mean of the two directions = symmetric_beta_matrix"] = all(
        np.allclose((D[b] + D[b].T) / 2, symmetric_beta_matrix(s, b)) for b in BETAS)
    # Lemma 2 of the supervisors' paper: for x > y, d(x | y) > d(y | x) if β < 2, and the reverse if β > 2.
    pair = {b: beta_matrix(np.array([[3.0], [2.0]]), b) for b in BETAS if b != 2}
    out["larger direction as in the papers"] = all((d[0, 1] > d[1, 0]) == (b < 2) for b, d in pair.items())

    R = {b: threshold_by_rate(D[b], 0.10) for b in BETAS}
    out["recurrence rate is 10% over both triangles"] = all(abs(R[b][off].mean() - 0.10) <= 1 / n for b in BETAS)
    A = R[0]
    diag, vert = line_lengths(A)
    out["asymmetric plot: diagonal and vertical lines cover every point"] = diag.sum() == vert.sum() == A.sum()
    a, b = rqa(A), rqa(A.T)
    out["swapping the two directions keeps the diagonal measures"] = all(
        np.isclose(a[k], b[k], equal_nan=True) for k in ("RR", "DET", "L", "ENTR", "DET3_DET2", "K2_lines"))
    out["swapping the two directions changes LAM (vertical against horizontal)"] = a["LAM"] != b["LAM"]
    return out


if __name__ == "__main__":
    results = run()
    for name, ok in results.items():
        print("ok  " if ok else "FAIL", name)
    raise SystemExit(not all(results.values()))
