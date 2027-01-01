"""Checks before any run: the plots and measures equal those of the first study, the entropy search is exact, and the rule
gives the recurrence rate that the source papers report for white noise.

    python self_check.py"""
import numpy as np
from scipy.stats import spearmanr

import market_windows  # noqa: F401  (puts src on the path)
import rule_against_beta as rb
import threshold_rules as tr
from rqadesc import geometry as averaged
from rqadesc_twoway import geometry as two_way


def brute_force(D):
    """Entropy at every distinct cutoff, counted block by block."""
    n = len(D)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing='ij')
    keep = np.abs(i - j) > 1
    off = ~np.eye(n, dtype=bool)
    best = (-1, None)
    for c in np.unique(D[off]):
        R = (D <= c) & off
        code = (R[:-1, :-1] + 2 * R[:-1, 1:] + 4 * R[1:, :-1] + 8 * R[1:, 1:])[keep]
        p = np.bincount(code, minlength=16) / keep.sum()
        S = -np.sum(p[p > 0] * np.log(p[p > 0]))
        if S > best[0] + 1e-12:
            best = (S, R.sum() / (n * (n - 1)))
    return best


def run():
    rng = np.random.default_rng(1)
    w = np.exp(np.cumsum(rng.normal(0, .3, (12, 63)), 1) * .5 + rng.normal(0, .3, (12, 63)))
    s = tr.states(w)
    D = tr.distances(s)
    old_d = [0, 1] + [2 + int(round((b + 2) * 6)) for b in tr.BETAS]
    results = {}
    for version, geo in (('averaged', averaged), ('two-direction', two_way)):
        r = tr.radii(D[version], tr.SHARES, .4)
        new = tr.measure_windows(D[version], r, tr.SHARES, .4, np.full(len(old_d), .4))
        ks = (3, 6, 12, 18)
        eps = geo.calibrate(s, old_d, ks)
        ref = geo.compute(s, eps, old_d, ks)                          # (windows, dissimilarities, rules, levels, measures)
        mine = new[:, :, :16].reshape(12, len(old_d), 4, 4, 14).transpose(0, 1, 3, 2, 4)
        results[f'{version}: same measures as the first study'] = np.abs(mine[..., :12] - ref[..., :12]).max() < 1e-4
        chosen = tr.chosen_by_entropy(D[version][:3, ::6])
        for b in range(3):
            for d in range(chosen.shape[1]):
                S, rr = brute_force(D[version][b, d * 6])
                assert abs(S - chosen[b, d, 1]) < 1e-9 and abs(rr - chosen[b, d, 0]) < 1e-9
        results[f'{version}: entropy search equals counting every block at every cutoff'] = True
        again = tr.chosen_by_entropy(tr.distances(tr.states(7.3 * w))[version])
        results[f'{version}: multiplying a window by a constant changes nothing'] = \
            np.abs(again[..., 0] - tr.chosen_by_entropy(D[version])[..., 0]).max() < 2e-3
    i2 = 2 + list(tr.BETAS).index(2)
    results['β = 2 is the same in both versions'] = np.allclose(D['averaged'][:, i2], D['two-direction'][:, i2])
    x = rng.random((20, 400, 1))                                      # uniform white noise, one value per state, as in the papers
    noise = np.sqrt(((x[:, :, None] - x[:, None]) ** 2).sum(-1))[:, None]
    c = tr.chosen_by_entropy(noise)
    eps = 1 - np.sqrt(1 - c[:, 0, 0].mean())
    results[f'uniform white noise: cutoff {eps:.3f} (paper: about 0.293), recurrence rate {c[:, 0, 0].mean():.2f}'] = abs(eps - .293) < .03
    v = rng.normal(size=(200, 6)).cumsum(1)
    code, weights = rb.quarter_weights(np.repeat(np.arange(20), 10), draws=3)
    picked = np.repeat(np.arange(200), weights[1][code].astype(int))             # a draw is the same as repeating whole quarters
    r = rb.ranking_change(v, np.zeros(200), code, weights)
    ranks = np.argsort(np.argsort(v, 0), 0)
    results['ranking score equals 1 - rank correlation, also in a resampled draw'] = \
        np.allclose(r[0], 1 - spearmanr(v).statistic) and np.allclose(r[1], 1 - np.corrcoef(ranks[picked].T))
    return results


if __name__ == '__main__':
    for name, ok in run().items():
        print('ok    ' if ok else 'FAILED', name)
