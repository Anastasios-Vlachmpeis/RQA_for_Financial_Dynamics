"""Turns the saved scenarios into the tables and pass marks used in the notebook."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import beta_search as B

VERSIONS = {'sym': 'symmetric', 'asym': 'asymmetric'}
near = lambda x, y, tol: np.abs(np.asarray(x) - y) < tol

def load(file):
    return pickle.loads(Path(file).read_bytes())

def boot(x, seed=0, n=2000):
    x = np.asarray(x); r = np.random.default_rng(seed)
    return np.quantile(x[r.integers(0, len(x), (n, len(x)))].mean(1), [.025, .975])

def scenarios(runs):
    """One row per scenario and plot version."""
    inner = np.isin(B.WIDE, B.GRID); rows = []
    for v in VERSIONS:
        curve = np.array([r['score'][v, 'auc'] for r in runs])
        loss = curve.max(1, keepdims=True) - curve
        for i, r in enumerate(runs):
            c, t = curve[i], r['tune']; g = c[inner]; ok = B.GRID[g >= g.max() - .001]
            others = np.delete(loss, i, 0)[:, inner].mean(0); const = float(B.GRID[others.argmin()])
            at = lambda b: float(np.interp(b, B.GRID, g))
            soft_pick = t[v, 'soft'].argmax(); h = t[v, 'hard']; rule = r['rule']
            rows.append(dict(k=r['sc']['k'], version=v, noise_beta=r['sc']['beta'], shape=r['sc']['shape'], noise=r['sc']['noise'],
                move=r['sc']['move'], span=r['sc']['span'], best_auc=c.max(), best_beta=B.WIDE[c.argmax()],
                low=ok.min(), high=ok.max(), width=ok.max() - ok.min(), constant=const, auc_constant=at(const), auc_log=at(0), auc_euclid=at(2),
                auc_grid=at(B.GRID[t[v, 'auc'].argmax()]), best_soft=B.GRID[soft_pick], best_hard=B.GRID[h.argmax()], soft_cost=h.max() - h[soft_pick],
                rule=rule['est'], rule_se=rule['se'], declined=rule['declined'],
                auc_rule=at(const) if rule['declined'] else at(np.clip(rule['est'], B.LO, B.HI)), auc_truth=at(r['sc']['beta'])))
    return pd.DataFrame(rows)

def searches(runs):
    """One row per search. short = AUC missing compared with the 0.1 grid, on the tuning windows."""
    s = pd.DataFrame([x for r in runs for x in r['search']])
    best = {(r['sc']['k'], v, m): r['tune'][v, m].max() for r in runs for v in VERSIONS for m in B.METRICS}
    s['short'] = [best[k, v, 'auc'] - a for k, v, a in zip(s.k, s.version, s.tune_auc)]
    s['short_own'] = [best[k, v, m] - a for k, v, m, a in zip(s.k, s.version, s.metric, s.value)]
    return s

def search_table(s):
    g = s.groupby(['version', 'method'])
    t = pd.DataFrame({'finds the best AUC (%)': g.short.apply(lambda x: 100*(x < .001).mean()),
        'finds the best of its own score (%)': g.short_own.apply(lambda x: 100*(x < .001).mean()), 'median evaluations': g.evals.median()})
    spread = s.groupby(['version', 'method', 'k']).tune_auc.agg(np.ptp); b = s.groupby(['version', 'method', 'k']).beta.agg(np.ptp)
    t['starts agree (%)'] = 100*(spread < .001).groupby(['version', 'method']).mean()
    t['largest gap in beta between starts (median)'] = b.groupby(['version', 'method']).median()
    single = s[s.start.isna()].method.unique(); t.loc[t.index.get_level_values(1).isin(single), t.columns[-2:]] = np.nan
    return t.round(2)

def marks(runs):
    """The pass marks fixed in design_and_pass_marks.md, for each plot version."""
    d, s = scenarios(runs), searches(runs); t = search_table(s); rows = []
    for v, name in VERSIONS.items():
        q = d[d.version == v]; inside = 100*(q.best_beta.abs() < 2.95).mean()
        rows.append((name, 'best beta inside -3 to 3', f'{inside:.0f}% of scenarios', inside >= 95))
        for m in t.loc[v].index:
            r = t.loc[(v, m)]
            rows.append((name, f'search finds it: {m}', f"{r.iloc[0]:.0f}% with {r['median evaluations']:.0f} evaluations", r.iloc[0] >= 95 and r['median evaluations'] <= 30.5))
            if np.isfinite(r['starts agree (%)']): rows.append((name, f'starts agree: {m}', f"{r['starts agree (%)']:.0f}%", r['starts agree (%)'] >= 95))
        x = 100*(q.soft_cost < .005).mean(); rows.append((name, 'soft plot points to the hard plot\'s beta', f'{x:.0f}% of scenarios', x >= 90))
        for m in t.loc[v].index:
            z = s[(s.version == v) & (s.method == m)].groupby('k').score_auc.mean() - q.set_index('k').auc_constant; lo, hi = boot(z)
            rows.append((name, f'beats one fixed beta: {m}', f'{z.mean():+.4f} AUC [{lo:+.4f}, {hi:+.4f}]', lo > 0))
    return pd.DataFrame(rows, columns=['plot', 'mark', 'result', 'pass'])

def choices(d):
    """Average AUC lost on the scoring windows, compared with the best beta in hindsight."""
    names = dict(auc_grid='0.1 grid on tuning windows (uses the hidden levels)', auc_rule='noise rule (series alone)', auc_truth='the beta built into the noise',
                 auc_constant='best single beta from the other scenarios', auc_log='always beta = 0', auc_euclid='always beta = 2 (Euclidean)')
    inner = d.assign(**{k: d.best_auc - d[k] for k in names}); g = inner.groupby('version')[list(names)]
    return pd.concat({'average': g.mean().T, 'worst 5%': g.quantile(.95).T}, axis=1).rename(names).round(4)
