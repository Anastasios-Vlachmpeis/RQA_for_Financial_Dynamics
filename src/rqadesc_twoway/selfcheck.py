"""Checks of both two-direction packages. Run: python -m rqadesc_twoway.selfcheck (src on the path)."""
import numpy as np

from geobench import arms as old_arms, rqa
from geobench_twoway import arms
from recplay.recurrence import beta_matrix, threshold_by_rate
from rqadesc import data, geometry as old, k2
from rqadesc_twoway import geometry as g, kernel


def run():
    xs, meta = data.pure_windows('persistence', series=2)
    x = xs[0] / np.median(xs[0])
    s = g.states(x, meta.end[meta.path == 0].to_numpy()[:40])
    n, out = s.shape[1], {}
    out['β matrices equal recplay.beta_matrix (all 49 β)'] = all(
        np.allclose(g.dissimilarity(s[:3], 2 + i), [beta_matrix(p, b) for p in s[:3]], rtol=1e-9, atol=0)
        for i, b in enumerate(g.BETAS))
    # rounding aside; allclose at relative 1e-6 because the two formulas cancel differently for near-equal states
    out['mean of the two directions equals the averaged version'] = all(
        np.allclose((D + D.transpose(0, 2, 1)) / 2, old.dissimilarity(s, d), rtol=1e-6, atol=1e-12)
        for d in range(2, len(g.DISS)) for D in [g.dissimilarity(s, d)])
    eps_old, eps = old.calibrate(s), g.calibrate(s)
    same = [0, 1, g.DISS.index('β = 2')]
    out['raw E, log E and β = 2: every plot identical to the averaged version'] = all(
        np.array_equal(a[2], b[2]) for d in same
        for a, b in zip(g.plots(g.dissimilarity(s, d), eps[d]), old.plots(old.dissimilarity(s, d), eps_old[d])))
    P = {d: list(g.plots(g.dissimilarity(s, d), eps[d])) for d in range(len(g.DISS))}
    _, q = g.levels(n)
    out['fixed recurrence rate: exact number of points in every plot'] = all(
        (R.sum((1, 2)) == 2 * q[li]).all() for d in P for ri, li, R in P[d] if ri == 1)
    out['FAN: exactly k points per column'] = all((R.sum(1) == g.KS[li]).all() for d in P for ri, li, R in P[d] if ri == 2)
    pick = [P[d][j] for d in (0, 2, 14, 20, 30, 50) for j in range(0, 32, 3)]
    R = np.concatenate([p[2] for p in pick]); A, B = np.roll(R, 1, 0), np.roll(R, 2, 0)
    mine = kernel.measures(R, A, B)
    ref = np.column_stack([old.plot_measures(R, A, B), *k2.k2_batch(R)])
    out[f'compiled measures and K2 equal the old code ({len(R)} plots)'] = np.allclose(mine, ref, atol=1e-10)
    s3 = 3.7 * s
    out['volatility level is invisible to the scale-free rules (share of identical plots)'] = np.mean(
        [np.array_equal(a[2], b[2]) for d in P for a, b in zip(P[d], g.plots(g.dissimilarity(s3, d), eps[d])) if a[0] > 0])
    out['benchmark: Euclidean arms identical to geobench'] = all(
        np.array_equal(arms.plots(x, meta.end[:40], a), old_arms.plots(x, meta.end[:40], a)) for a in arms.ARMS if a[0][0] == 'E')
    out['benchmark: β arms at 10% equal recplay.threshold_by_rate'] = all(
        np.array_equal(arms.plots(x, meta.end[:10], (f'β = {b:g}', 'global')).astype(bool),
                       [threshold_by_rate(beta_matrix(p, b), 0.10) for p in g.states(x, meta.end[:10])]) for b in arms.BETAS)
    return out


if __name__ == '__main__':
    for name, ok in run().items():
        print(name, ok, sep=': ')
