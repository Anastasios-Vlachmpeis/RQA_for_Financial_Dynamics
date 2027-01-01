"""Scores the predictions written down before the run, from the saved tables."""
import numpy as np
import pandas as pd

import rule_against_beta as rb
import summarise as s
import threshold_rules as tr

NAMES = ['rule_against_beta', 'chosen_recurrence_rate', 'separation', 'surrogate_copies', 'links', 'simulation_separation', 'simulation_rates',
         'other_settings_rule_against_beta', 'other_settings_chosen_rate', 'medians_by_regime', 'around_onsets']


THRESHOLD = 'fixed threshold'


def current_name(text):
    """The frozen files and the saved tables use an older name for the fixed threshold."""
    return text.replace(rb.RADIUS, THRESHOLD)


RULE_SETS = {current_name(name): [(current_name(rule), setting) for rule, setting in rules] for name, rules in rb.RULE_SETS.items()}


def load():
    out = {n: pd.read_csv(s.TABLES / f'{n}.csv.gz') for n in NAMES}
    for t in out.values():
        for c in {'rule', 'rules'} & set(t):
            t[c] = t[c].map(current_name)
    return out


def main_test(t, indices=('all eight', 'six new indices')):
    """Which measures pass the three marks, per β version and set of rules."""
    r = t[t.scored_by == 'ranking']
    a, b = (r[r.indices == i].set_index(['version', 'rules', 'measure']) for i in indices)
    out = pd.DataFrame({'ratio': a.ratio, 'low': a.low, 'high': a.high, 'six new: ratio': b.ratio, 'six new: low': b.low,
                        'indices above 1': a.indices_above_1.astype(int)})
    out['passes'] = (out.low > 1) & (out['six new: low'] > 1) & (out['indices above 1'] >= 6)
    return out


def verdicts(t):
    p = main_test(t).passes.groupby(['version', 'rules'], sort=False).sum().unstack('version')
    return p.map(lambda n: f'{n} of 6, {"holds" if n >= 5 else "fails"}')


def _share(x):
    return f'{100 * np.mean(x):.0f}%'


def predictions(T):
    """{(prediction, version): (result, verdict)}"""
    out = {}
    def put(name, version, text, ok):
        out[name, version] = f'{text}: {"holds" if ok else "fails"}'
    passed = main_test(T['rule_against_beta']).passes.sort_index()
    for version in tr.VERSIONS:
        at = lambda t: t[t.version == version]
        n = [int(passed[version, k].sum()) for k in (rb.MAIN, 'four rules, equally full, without fixed threshold')]
        put('Main: the rule matters more than β', version, f'{n[0]} of 6 measures', n[0] >= 5)
        put('Without fixed threshold it no longer holds', version, f'{n[1]} of 6 measures pass', n[1] < 5)
        c = at(T['chosen_recurrence_rate']).set_index('dissimilarity')
        put('Microstate entropy plots fuller than 30%', version, f'{100 * c.average.min():.0f} to {100 * c.average.max():.0f}%', c.average.min() > .3)
        x = 100 * c.average[[f'β = {b:g}' for b in tr.BETAS if 0 <= b <= 4]]
        put('Chosen rate changes under 5 points over β 0 to 4', version, f'{x.max() - x.min():.1f} points', x.max() - x.min() < 5)
        cols = [k for k in c if k.endswith('level removed')]
        b = c[c.index.str.startswith('β')]
        sh = [((b[k] - .5).abs() < .05).mean() for k in cols]
        put('Chosen rate says little about the regime, level removed', version, ', '.join(map(_share, sh)) + ' of β', min(sh) > .5)
        q = at(T['simulation_separation']); q = q[(q.windows == 'level') & (q.rule == tr.OWN)]
        put('Pure level change invisible to microstate entropy', version, f'AUC {q.auc.min():.3f} to {q.auc.max():.3f}', (q.auc - .5).abs().max() < 1e-6)
        k = at(T['links']); k = k[(k.kind == 'with microstate entropy') & (k.rule == rb.RATE) & (k.setting == 'equally full')].groupby('measure')['value'].median()
        put('Orders windows like an equally full fixed recurrence rate', version, f'median ρ {k.min():.2f} to {k.max():.2f}', (k > .8).sum() >= 4)
        g = at(T['simulation_rates']); g = g[g.dissimilarity.isin([f'β = {b}' for b in range(5)])].set_index(['windows', 'regime', 'dissimilarity']).sort_index()
        noise, clustered = g.loc['white noise', 0], g.loc['persistence', 1]
        ok = [(noise.rate > clustered.rate).mean(), (noise.entropy > clustered.entropy).mean(), (noise[f'LAM, {tr.OWN}'] < clustered[f'LAM, {tr.OWN}']).mean()]
        put('White noise: fuller, higher entropy, lower LAM than clustered', version, ', '.join(map(_share, ok)) + ' of β', min(ok) == 1)

        e = at(T['separation']); e = e[e.indices == 'all eight']
        old = e[e.setting.isin(['5%', '10%', '20%', '31%'])]
        h = old[(old['values'] == 'as is') & (old.comparison == 'high vs low volatility')]
        r = h[(h.rule == THRESHOLD) & (h.measure == 'RR') & ((h.beta > 0) | (h.dissimilarity == 'Euclidean (raw)'))]
        st = h[h.measure.isin(s.LINES)].assign(d=lambda f: (f.auc - .5).abs()).groupby('rule').d.median()
        put('Fixed threshold: emptier when volatile, strongest separation', version,
            f'{_share(r.high < .5)}; {st[THRESHOLD]:.2f} against {st[rb.RATE]:.2f} and {st[rb.FAN]:.2f}', (r.high < .5).mean() >= .95 and st[THRESHOLD] > max(st[rb.RATE], st[rb.FAN]))
        sh = [((f.auc - .5).abs() < .05).mean() for _, f in old[(old['values'] == 'level removed') & old.measure.isin(rb.SIX)].groupby('comparison')]
        put('Little left once the level is removed', version, ', '.join(map(_share, sh)) + ' of settings', min(sh) > .5)
        j = old[(old.comparison == 'jump-heavy vs rest') & (old.rule == rb.FAN) & (old.setting == '10%') & old.beta.notna()]
        up, down = [(j[(j.measure == 'ASYM') & (j['values'] == v)].low > .5).mean() for v in ('as is', 'level removed')], [(j[(j.measure == 'LAM') & (j['values'] == v)].high < .5).mean() for v in ('as is', 'level removed')]
        put('Jumps under FAN: one-way share up, with and without level', version, ', '.join(map(_share, up)) + ' of β', min(up) >= .95)
        put('Jumps under FAN: LAM down, with and without level', version, ', '.join(map(_share, down)) + ' of β', min(down) >= .95)
        u = at(T['surrogate_copies'])
        z = u[(u.copies == 'shuffled') & u.setting.isin(['5%', '10%', '20%', '31%'])].groupby('measure').median_z.apply(lambda v: (v > 1).mean())
        put('LAM beats shuffled copies; DET, L, TT do not', version, f"{_share(z['LAM'])}; " + ', '.join(_share(z[m]) for m in ('DET', 'L', 'TT')), z['LAM'] >= .95 and max(z['DET'], z['L'], z['TT']) < .95)
        i = u[(u.copies == 'IAAFT') & u.measure.isin(['DET', 'L', 'LAM', 'TT'])]
        put('Over 80% of windows inside the IAAFT spread', version, _share(i.inside > .8) + ' of settings', (i.inside > .8).mean() >= .95)
        l = at(T['links']); l = l[(l.kind == 'K2 with L') & (l.estimable >= .9)]
        put('K₂ is L turned around', version, f"{_share(l['value'] <= -.8)} of settings", (l['value'] <= -.8).mean() >= .8)
    return pd.Series(out).unstack()[list(tr.VERSIONS)].reindex(dict.fromkeys(k for k, _ in out))
