"""Does the threshold rule change the RQA measures more than β does?

Two swaps are compared for every measure: change the rule and keep β, or change β and keep the rule. Each swap is scored by
1. ranking: 1 - rank correlation over the windows of an index. 0 means both settings order the windows the same way.
2. separation: change in AUC between two kinds of windows, such as high and low volatility.
3. value: average change of the measure itself.
The answer is the ratio: average over all rule swaps / average over all β swaps. Above 1, the rule matters more.
Intervals resample whole calendar quarters, all indices together."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import market_windows as mw
import threshold_rules as tr
from rqadesc import stats

SIX = ['DET', 'L', 'Lmax', 'ENTR', 'LAM', 'TT']
RATE, FAN, RADIUS = 'fixed recurrence rate', 'FAN', 'fixed radius'
OWN = (tr.OWN, 'own')
# main test first; the others show what the answer depends on
RULE_SETS = {
    'four rules, equally full': [(r, 'equally full') for r in (RADIUS, RATE, FAN)] + [OWN],
    'four rules, equally full, without fixed radius': [(r, 'equally full') for r in (RATE, FAN)] + [OWN],
    'three earlier rules, 10%': [(r, '10%') for r in (RADIUS, RATE, FAN)],
    'two earlier rules, 10%, without fixed radius': [(r, '10%') for r in (RATE, FAN)],
    'four rules as normally used': [(r, '10%') for r in (RADIUS, RATE, FAN)] + [OWN],
}
MAIN = 'four rules, equally full'
DRAWS = 1000


def swaps(rules, betas):
    """Index pairs into settings ordered as (rule, β): rule swaps and β swaps."""
    at = lambda r, b: r * betas + b
    return (np.array([(at(a, b), at(c, b)) for a, c in combinations(range(rules), 2) for b in range(betas)]),
            np.array([(at(r, a), at(r, c)) for a, c in combinations(range(betas), 2) for r in range(rules)]))


def ratio(change, rule, beta):
    """change (..., settings, settings) -> average over rule swaps, over β swaps, and their ratio."""
    a = np.nanmean(change[..., rule[:, 0], rule[:, 1]], -1)
    b = np.nanmean(change[..., beta[:, 0], beta[:, 1]], -1)
    return a, b, a / b


def quarter_weights(quarters, draws=DRAWS, seed=0):
    names, code = np.unique(quarters, return_inverse=True)
    w = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws).astype(float)
    return code, np.vstack([np.ones(len(names)), w])                   # row 0 is the data as they are


def ranking_change(v, symbol, code, weights):
    """v (windows, settings) -> (1 + draws, settings, settings): 1 - rank correlation, ranks taken within each index."""
    z = np.empty(v.shape)
    for s in np.unique(symbol):
        i = symbol == s
        r = rankdata(v[i], axis=0)
        z[i] = (r - r.mean(0)) / np.where(r.std(0) > 0, r.std(0), np.nan)
    Q = weights.shape[1]
    zz = np.stack([z[code == q].T @ z[code == q] for q in range(Q)]).reshape(Q, -1)
    zs = np.stack([z[code == q].sum(0) for q in range(Q)])
    n = weights @ np.bincount(code, minlength=Q)
    K = v.shape[1]
    mean = (weights @ zs) / n[:, None]
    cov = (weights @ zz).reshape(-1, K, K) / n[:, None, None] - mean[:, :, None] * mean[:, None]
    sd = np.sqrt(np.einsum('bii->bi', cov))
    return 1 - cov / (sd[:, :, None] * sd[:, None])


def settings(values, version, rules, betas, measure):
    """(windows, rules x β) values of one measure. `values`: (windows, versions, dissimilarities, plots, measures)."""
    cols = [tr.PLOTS.index(r) for r in rules]
    d = [2 + list(tr.BETAS).index(b) for b in betas]
    v = values[:, tr.VERSIONS.index(version)][:, d][:, :, cols, tr.MEASURES.index(measure)]
    return v.transpose(0, 2, 1).reshape(len(v), -1).astype(float)


def score(values, meta, rule_sets=RULE_SETS, betas=tr.BETAS, measures=SIX, per_index=True, by=('ranking',), symbols=None):
    """One row per version, rule set, measure and way of scoring."""
    rows = []
    keep = np.ones(len(meta), bool) if symbols is None else meta.symbol.isin(symbols).to_numpy()
    meta, values = meta[keep].reset_index(drop=True), values[keep]
    symbol = meta.symbol.to_numpy()
    code, weights = quarter_weights(meta.quarter)
    groups = mw.comparisons(meta)
    for version in tr.VERSIONS:
        for name, rules in rule_sets.items():
            swap = swaps(len(rules), len(betas))
            for m in measures:
                v = settings(values, version, rules, betas, m)
                base = dict(version=version, rules=name, measure=m)
                def add(kind, a, b, r, **more):
                    rows.append(dict(base, scored_by=kind, rule_swap=a[0], beta_swap=b[0], ratio=r[0],
                                     low=np.nanquantile(r[1:], .025), high=np.nanquantile(r[1:], .975), **more))
                if 'ranking' in by:
                    more = {}
                    if per_index:
                        one = {s: ratio(ranking_change(v[symbol == s], symbol[symbol == s], code[symbol == s], weights[:1]), *swap)[2][0]
                               for s in np.unique(symbol)}
                        more = dict(indices_above_1=sum(x > 1 for x in one.values()), lowest_index=min(one.values()))
                    add('ranking', *ratio(ranking_change(v, symbol, code, weights), *swap), **more)
                if 'value' in by:
                    diff = lambda p: np.abs(v[:, p[:, 0]] - v[:, p[:, 1]]).mean(1)
                    sums = [weights @ np.bincount(code, diff(p), weights.shape[1]) / (weights @ np.bincount(code)) for p in swap]
                    add('value', *sums, sums[0] / sums[1])
                if 'separation' in by:
                    for c, grp in groups.items():
                        k = grp >= 0
                        auc, VA, VB = stats.placements(v[k], grp[k])
                        q = meta.quarter.to_numpy()[k]
                        draws = np.vstack([auc, stats.boot_auc(VA, VB, q[grp[k] == 1], q[grp[k] == 0])])
                        add(c, *ratio(np.abs(draws[:, :, None] - draws[:, None]), *swap))
    return pd.DataFrame(rows)
