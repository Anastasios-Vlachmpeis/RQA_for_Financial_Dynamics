"""Identity and agreement checks. Run: python -m geobench.selfcheck (with src on the path)."""
import numpy as np

from geobench import arms, rqa, sim
from recplay.rqa import line_lengths, rqa as recplay_rqa


def run():
    r, reg = sim.simulate(400, seed=0)
    x = sim.daily_rv(r)
    ends = np.arange(arms.W + 22, 395)
    states = arms.embed_windows(x, ends)
    results = {}

    # 1. β = 2 divergence is half the squared Euclidean distance, so global plots are identical.
    f = 0.5 * np.einsum('bijk,bijk->bij', states[:, :, None] - states[:, None], states[:, :, None] - states[:, None])
    results['β = 2 plots equal raw Euclidean'] = np.array_equal(
        arms.threshold(f, 'global'), arms.threshold(arms.dissimilarity(states, 'Euclidean (raw)'), 'global'))

    # 2. β → 0 is close to log-Euclidean at m = 4.
    s = states
    d0 = 0.5 * np.einsum('bijk,bijk->bij', s[:, :, None] - s[:, None], -1 / s[:, :, None] + 1 / s[:, None])
    differ = (arms.threshold(d0, 'global') != arms.threshold(arms.dissimilarity(s, 'Euclidean (log)'), 'global')).mean()
    results['β = 0 vs log-Euclidean, share of pixels that differ'] = round(float(differ), 4)

    # 3. Densities: global ≈ 10%, FAN exactly k per column.
    n = arms.N_STATES
    for rule in arms.THRESHOLDS:
        R = arms.threshold(arms.dissimilarity(s, 'β = 1'), rule)
        results[f'{rule} density'] = round(float(R.sum((1, 2)).mean() / (n * (n - 1))), 4)
    R = arms.threshold(arms.dissimilarity(s, 'β = 1'), 'FAN')
    results['FAN: every column has k points'] = bool((R.sum(1) == arms.FAN_K).all())

    # 4. Vectorised RQA agrees with recplay.rqa on symmetric plots.
    R = arms.threshold(arms.dissimilarity(s[:50], 'Euclidean (log)'), 'global')
    mine = rqa.rqa_batch(R)
    ref = np.array([[recplay_rqa(p)[k] for k in ('DET', 'L', 'ENTR', 'LAM')] for p in R])
    lmax = np.array([line_lengths(p)[0].max() for p in R])
    ok = np.allclose(mine[:, [0, 1, 3, 4]], ref) and np.array_equal(mine[:, 2], lmax)
    results['RQA matches recplay.rqa (DET, L, ENTR, LAM, Lmax)'] = bool(ok)
    results['symmetric plot: LAM_h equals LAM'] = bool(np.allclose(mine[:, 4], mine[:, 6]))
    return results


if __name__ == '__main__':
    for k, v in run().items():
        print(f'{k}: {v}')
