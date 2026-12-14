"""Checks that the plot settings do what the plan says."""
import numpy as np

from geobench import arms
from . import data, geometry as g


def run():
    xs, meta = data.pure_windows('persistence', series=2)
    x = xs[0] / np.median(xs[0])
    s = g.states(x, meta.end[meta.path == 0].to_numpy()[:60])
    eps = g.calibrate(s)
    n = s.shape[1]
    rr, _ = g.levels(n)
    out = {}
    plots = {d: list(g.plots(g.dissimilarity(s, d), eps[d])) for d in range(len(g.DISS))}
    i2 = g.DISS.index('β = 2'); i0 = g.DISS.index('β = 0')
    out['β = 2 equals raw Euclidean, every rule and level (share of identical plots)'] = np.mean(
        [np.array_equal(a[2], b[2]) for a, b in zip(plots[i2], plots[0])])
    def jac(A, B):
        return ((A & B).sum() / (A | B).sum())
    for b in (-1 / 6, 0, 1 / 6):
        i = g.DISS.index(f'β = {np.round(b, 6):.4g}')
        out[f'β = {b:+.2f} vs log-Euclidean, fixed density, overlap'] = np.mean(
            [jac(a[2], c[2]) for a, c in zip(plots[i], plots[1]) if a[0] == 1])
    dens = [p[2].sum((1, 2)) / (n * (n - 1)) for p in plots[5] if p[0] == 1]
    out['fixed density: recurrence rate equals k/(n-1) (largest error)'] = max(np.abs(d - r).max() for d, r in zip(dens, rr))
    fan = [p for p in plots[5] if p[0] == 2]
    out['FAN: every column has exactly k points'] = all((p[2].sum(1) == k).all() for p, k in zip(fan, g.KS))
    out['mutual FAN is symmetric'] = all(np.array_equal(p[2], p[2].transpose(0, 2, 1)) for p in plots[5] if p[0] == 3)
    k6 = g.KS.index(6)
    fan_log = [p for p in plots[1] if p[0] == 2]
    out['FAN k=6 equals geobench FAN (log-Euclidean)'] = np.array_equal(fan_log[k6][2], arms.threshold(g.dissimilarity(s, 1), 'FAN'))
    fr = [p[2].sum((1, 2)).mean() / (n * (n - 1)) for p in plots[5] if p[0] == 0]
    out['fixed radius: average rate on calibration windows vs target (largest error)'] = max(abs(a - b) for a, b in zip(fr, rr))
    s3 = s * 3.7
    same = []
    for d in range(len(g.DISS)):
        for a, b in zip(plots[d], g.plots(g.dissimilarity(s3, d), eps[d])):
            if a[0] in (1, 2, 3):
                same.append(np.array_equal(a[2], b[2]))
    out['scale x by 3.7: density, FAN, mutual FAN plots unchanged (share)'] = np.mean(same)
    res = g.compute(s[:10], eps)
    out['compute output finite'] = bool(np.isfinite(res).all())
    return out


if __name__ == '__main__':
    for k, v in run().items():
        print(f'{k}: {v}')
