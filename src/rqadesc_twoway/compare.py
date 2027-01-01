"""Score the study's frozen predictions and its main findings on one set of summary tables, so that the averaged and
the two-direction runs go through the same code. The scoring rules are those of the notebooks in studies/rqa_by_regime."""
from pathlib import Path

import numpy as np
import pandas as pd

RATE = 'fixed recurrence rate'
RULES = ['fixed threshold', RATE, 'FAN', 'mutual FAN']
RENAMED = {'fixed density': RATE, 'fixed radius': 'fixed threshold'}
NAMES = ['separation_P1', 'curves_P1', 'separation_P3', 'separation_P5', 'separation_S', 'timing', 'surrogates',
         'fan_overlap', 'redundancy', 'separation_K2', 'k2_link', 'surrogates_K2']
COMPS = ['high vs low volatility', 'jump-heavy vs rest', 'crisis vs calm episodes']
LINES = ['DET', 'L', 'ENTR', 'LAM', 'TT']


def load(folder):
    """All tables of one run, with the current rule names. The frozen code and the saved tables use older ones."""
    return {n: pd.read_csv(Path(folder) / f'{n}.csv.gz').replace({'rule': RENAMED}) for n in NAMES}


def _pct(x):
    return f'{100 * x:.0f}%'


def _by(f, keys, fn):
    return pd.Series({k: fn(g) for k, g in f.groupby(keys)})


def _has_half(g):
    return bool(((g.lo <= 0.5 + 1e-9) & (g.hi >= 0.5 - 1e-9)).all())


def _pooled(sur):
    """Surrogate shares and z values, real markets pooled by their number of windows."""
    s = sur[sur.subset == 'all'] if 'subset' in sur else sur.assign(metric='K2')
    s = s.assign(kind=np.where(s.source.str.startswith('P1'), s.source.str.replace('P1_', 'sim: '), 'real'))
    num = ['z_iaaft_med', 'inside_iaaft', 'z_shuf_med', 'inside_shuf']
    w = s.assign(**{c: s[c] * s.n for c in num})
    g = w.groupby(['kind', 'group', 'diss', 'rule', 'k', 'metric'])[num + ['n']].sum()
    return g[num].div(g.n, axis=0).reset_index()


def _delay(s):
    s = s.sort_values('offset')
    pre, full = s[s.offset < 0]['mean'].mean(), s['mean'].iloc[-1]
    if abs(full - pre) < 1e-9:
        return np.nan
    after = s[(s.offset >= 0) & ((s['mean'] - pre) / (full - pre) >= 0.5)]
    return after.offset.min() if len(after) else np.nan


def predictions(T):
    """{prediction: (result, holds)} for the 15 frozen predictions and the 5 on K2."""
    out = {}
    sep, cur = T['separation_P1'], T['curves_P1']
    lv = sep[sep.comparison == 'P1 level']
    s = _by(lv[lv.rule != 'fixed threshold'], ['rule', 'k', 'metric'], _has_half).mean()
    out['L1 level invisible unless the threshold is fixed'] = (f'{_pct(s)} of curves', s >= .95)
    fr = lv[lv.rule == 'fixed threshold']
    blind = _by(fr[fr.diss.isin(['Euclidean (log)', 'β = 0'])], ['rule', 'k', 'metric'], _has_half).mean()
    rr = fr[fr.metric == 'RR']
    below = (rr[(rr.beta > 0) | (rr.diss == 'Euclidean (raw)')].hi < .5).mean()
    above = (rr[rr.beta < 0].lo > .5).mean()
    grow = np.median([np.corrcoef(g.beta.abs(), (g.auc - .5).abs())[0, 1]
                      for _, k in rr[rr.beta.notna()].groupby('k') for g in (k[k.beta > 0], k[k.beta < 0])])
    out['L2 fixed threshold: log-E and β = 0 blind; RR down for β > 0, up for β < 0; grows with |β|'] = (
        f'{_pct(blind)}; {_pct(below)}, {_pct(above)}; correlation {grow:.2f}', min(blind, below, above) >= .95 and grow > 0)
    ps = sep[(sep.comparison == 'P1 persistence') & sep.metric.isin(['DET', 'L', 'Lmax', 'LAM', 'TT'])]
    s = (ps.lo > .5).mean()
    out['P1 clustered regime has higher DET, L, Lmax, LAM, TT everywhere'] = (f'{_pct(s)} of points', s >= .95)
    pc = cur[(cur.comparison == 'P1 persistence') & (cur.rule == RATE) & cur.metric.isin(LINES)]
    a, b = (pc.best_beta.abs() <= .5).mean(), (pc.auc_log > pc.auc_raw).mean()
    out['P2 fixed recurrence rate: best near β = 0, log-E above raw E'] = (f'{_pct(a)}; {_pct(b)} of curves', a >= .5 and b >= .5)
    pf = cur[(cur.comparison == 'P1 persistence') & cur.rule.isin(['FAN', 'mutual FAN']) & cur.metric.isin([*LINES, 'Lmax'])]
    s = pf.flat.mean()
    out['P3 FAN and mutual FAN flat in β'] = (f'{_pct(s)} of curves', s >= .95)
    jp = sep[(sep.comparison == 'P1 jumps') & (sep.beta >= 1) & sep.metric.isin([*LINES, 'Lmax', 'RR'])]
    for rule in (RATE, 'fixed threshold'):
        r = _by(jp[jp.rule == rule], ['k', 'metric'],
                lambda g: np.corrcoef(g.beta, (g.auc - .5).abs())[0, 1] if g.auc.std() > 0 else np.nan)
        out[f'J1 jumps, {rule}: separation grows with β above 1'] = (f'{_pct((r > 0).mean())} of curves', (r > 0).mean() >= .5)
    ja = sep[(sep.comparison == 'P1 jumps') & (sep.rule == 'FAN') & (sep.metric == 'ASYM')]
    s = (ja.lo > .5).mean()
    out['J2 FAN asymmetry higher with jumps everywhere'] = (f'{_pct(s)} of points', s >= .95)

    tim = T['timing']; tim = tim[(tim.k == 6) & tim.metric.isin(['DET', 'L', 'LAM', 'TT', 'ASYM', 'RR']) & (tim.generator != 'level')]
    auc = sep[sep.k == 6].set_index(['comparison', 'rule', 'diss', 'metric']).auc
    d = {gen: np.nanmedian([_delay(g) for (rule, dn, m), g in f.groupby(['rule', 'diss', 'metric'])
                            if abs(auc[f'P1 {gen}', rule, dn, m] - .5) >= .1]) for gen, f in tim.groupby('generator')}
    out['T1 measures react later to persistence than to jumps'] = (
        f"median {d['persistence']:.0f} against {d['jumps']:.0f} days", d['persistence'] > d['jumps'])

    fo = T['fan_overlap']; fo = fo[(fo.k == 6) & fo.beta.notna()]
    fan = fo[fo.rule == 'FAN']
    near = (fan[(fan.beta - 2).abs() <= 1].J_raw_med >= .9).mean()
    neg = (fan[fan.beta != 2].spearman_range < 0).mean()
    out['F1 FAN overlap with raw-E FAN ≥ 0.9 for β in 1–3'] = (f'{_pct(near)} of points', near >= .95)
    out['F1 overlap lower where states span large level changes'] = (f'{_pct(neg)} of points', neg >= .95)
    m = fan.merge(fo[fo.rule == RATE], on=['dataset', 'beta'], suffixes=('_fan', '_rate')); m = m[m.beta != 2]
    s = (m.J_raw_med_rate < m.J_raw_med_fan).mean()
    out['F2 overlap falls faster at a fixed recurrence rate than under FAN'] = (f'{_pct(s)} of points', s >= .95)

    S = _pooled(T['surrogates'])
    s = (S[S.kind != 'real'].z_iaaft_med.abs() <= .5).mean()
    out['S1 simulated windows match their IAAFT copies'] = (f'{_pct(s)} of settings', s >= .95)
    f4 = S[S.metric.isin(['DET', 'L', 'LAM', 'TT'])]
    a = (f4[(f4.kind == 'sim: persistence') & (f4.group == 1)].z_shuf_med > 1).mean()
    b = (f4[f4.kind == 'real'].z_shuf_med > 1).mean()
    out['S2 measures beat shuffled copies (clustered; real)'] = (f'{_pct(a)}; {_pct(b)} of settings', min(a, b) >= .95)
    s = (f4[f4.kind == 'real'].inside_iaaft > .8).mean()
    out['S3 real data: > 80% of windows inside the IAAFT spread'] = (f'{_pct(s)} of settings', s >= .95)

    p5 = T['separation_P5']
    hv = p5[p5.comparison == 'P5 high vs low volatility']
    rr = hv[(hv.rule == 'fixed threshold') & (hv.metric == 'RR') & ((hv.beta > 0) | (hv.diss == 'Euclidean (raw)'))]
    st = hv[hv.metric.isin(LINES)].assign(s=lambda f: (f.auc - .5).abs()).groupby('rule').s.median()
    a = (rr.hi < .5).mean()
    out['R1 fixed threshold: RR lower when volatile, and strongest separation'] = (
        f"{_pct(a)}; {st['fixed threshold']:.2f} against {st[RATE]:.2f} and {st['FAN']:.2f}", a >= .95 and st['fixed threshold'] > max(st[RATE], st['FAN']))
    r2 = []
    for c in COMPS:
        f = p5[(p5.comparison == f'P5 {c}, level removed') & p5.metric.isin([*LINES, 'Lmax'])]
        r2.append(((f.auc - .5).abs() < .05).mean())
    out['R2 little left once the level is removed'] = (', '.join(map(_pct, r2)) + ' of settings', min(r2) > .5)

    lk, sk = T['k2_link'], T['separation_K2']
    lk = lk[lk.dataset.isin(['P1 level', 'P1 persistence', 'P1 jumps', 'P5 high/low'])]
    c = lk[lk.coverage >= .9]
    s = (c.rho_L.abs() >= .8).mean()
    out['K1 K₂ is L turned around'] = (f'{_pct(s)} of settings, median ρ {c.rho_L.median():.2f}', s >= .8)
    key = ['comparison', 'diss', 'rule', 'k']
    L = pd.concat([sep, p5]); L = L[L.metric == 'L']
    comps = ['P1 level', 'P1 persistence', 'P1 jumps', *(f'P5 {c}' for c in COMPS)]
    m = sk[sk.comparison.isin(comps)].merge(L[key + ['auc']], on=key, suffixes=('_K2', '_L'))
    m = m[~((m.comparison == 'P1 level') & (m.rule != 'fixed threshold'))]
    s = (((m.auc_K2 - .5).abs() - (m.auc_L - .5).abs()).abs() <= .05).mean()
    out['K2 K₂ separates as strongly as L'] = (f'{_pct(s)} of settings', s >= .8)
    a = (lk[(lk.rule != 'fixed threshold') & (lk.k >= 3)].coverage >= .95).mean()
    b = (lk[(lk.rule == 'fixed threshold') & (lk.k <= 6)].coverage < .8).mean()
    out['K3 K₂ estimable without a fixed threshold, often not with one'] = (f'{_pct(a)}; {_pct(b)} of settings', a >= .95 and b >= .5)
    k4 = [((sk[sk.comparison == f'P5 {c}, level removed'].auc - .5).abs() < .05).mean() for c in COMPS]
    out['K4 little left of K₂ once the level is removed'] = (', '.join(map(_pct, k4)) + ' of settings', min(k4) > .5)
    r = T['surrogates_K2']; r = r[~r.source.str.startswith('P1')]
    w = r.assign(a=r.inside_iaaft * r.n).groupby(['diss', 'rule', 'k'])[['a', 'n']].sum()
    s = (w.a / w.n > .8).mean()
    out['K5 K₂ on real data: > 80% inside the IAAFT spread'] = (f'{_pct(s)} of settings', s >= .95)
    return out


def side_by_side(old, new):
    a, b = predictions(old), predictions(new)
    word = lambda ok: 'holds' if ok else 'fails'
    return pd.DataFrame([{'prediction': k, 'averaged': a[k][0], ' ': word(a[k][1]), 'two directions': b[k][0], '  ': word(b[k][1]),
                          'verdict': 'same' if bool(a[k][1]) == bool(b[k][1]) else 'CHANGED'} for k in a]).set_index('prediction')


def headline(T):
    """The numbers quoted in the summary of the averaged study (k = 6 unless said otherwise)."""
    p1, p3, p5, S = T['separation_P1'], T['separation_P3'], T['separation_P5'], _pooled(T['surrogates'])
    get = lambda t, comp, rule, m, d, k=6: t[(t.comparison == comp) & (t.rule == rule) & (t.metric == m) & (t.diss == d) & (t.k == k)].iloc[0]
    rng = lambda t, comp, rule, m: t[(t.comparison == comp) & (t.rule == rule) & (t.metric == m) & (t.k == 6) & t.beta.notna()].auc
    span = lambda s: f'{s.min():.2f} to {s.max():.2f}'
    ci = lambda r: f'{r.auc:.2f} [{r.lo:.2f}, {r.hi:.2f}]'
    out = {}
    for rule in RULES:
        out[f'persistence: LAM over β, {rule}'] = span(rng(p1, 'P1 persistence', rule, 'LAM'))
    for rule in (RATE, 'FAN'):
        out[f'persistence: ASYM over β, {rule}'] = span(rng(p1, 'P1 persistence', rule, 'ASYM'))
        out[f'jumps, simulated: ASYM over β, {rule}'] = span(rng(p1, 'P1 jumps', rule, 'ASYM'))
        for c in COMPS:
            out[f'{c}: ASYM over β, {rule}'] = span(rng(p5, f'P5 {c}', rule, 'ASYM'))
            out[f'{c}, level removed: ASYM over β, {rule}'] = span(rng(p5, f'P5 {c}, level removed', rule, 'ASYM'))
    for d in ('β = 0', 'β = 1', 'β = 4'):
        out[f'jump-heavy, level removed: FAN ASYM at {d}'] = ci(get(p5, 'P5 jump-heavy vs rest, level removed', 'FAN', 'ASYM', d))
        out[f'jump-heavy, level removed: FAN LAM at {d}'] = ci(get(p5, 'P5 jump-heavy vs rest, level removed', 'FAN', 'LAM', d))
    for rule in RULES:
        f = p5[(p5.comparison == 'P5 high vs low volatility, level removed') & (p5.rule == rule) & p5.beta.notna() & p5.metric.isin([*LINES, 'Lmax'])]
        out[f'high vs low, level removed: share of β settings away from 0.5, {rule}'] = _pct(((f.lo > .5) | (f.hi < .5)).mean())
    for rule in (RATE, 'FAN'):
        for d in ('β = 1', 'β = 4'):
            a, b = (get(p3, f'P3 {c}', rule, 'LAM', d).auc for c in ('clean', 'noise 0.1%'))
            out[f'persistence, LAM at {d}, {rule}: clean to heaviest noise'] = f'{a:.2f} to {b:.2f}'
    S = S[S.diss.str.startswith('β') & (S.diss != 'β = 2')]                      # ASYM is always zero at β = 2
    f = S[S.kind == 'real']
    for m in [*LINES, 'ASYM']:
        g = f[(f.metric == m) & (f.rule == RATE)]
        out[f'real windows inside the IAAFT spread, {m}, {RATE}'] = '–' if g.inside_iaaft.sum() == 0 else _pct(g.inside_iaaft.mean())
    for rule in (RATE, 'FAN'):
        for kind, name in (('sim: persistence', 'simulated clustered and choppy'), ('real', 'real')):
            g = S[(S.kind == kind) & (S.metric == 'ASYM') & (S.rule == rule)]
            out[f'ASYM of {name} windows inside the spread of shuffled copies, {rule}'] = '–' if g.inside_shuf.sum() == 0 else _pct(g.inside_shuf.mean())
    r = T['redundancy']; r = r[(r.kind == 'next β') & r.a.isin(LINES)]
    out['rank correlation between neighbouring β (lowest median)'] = f"{r.groupby(['rule', 'a']).spearman.median().min():.2f}"
    return pd.Series(out)


def changes(old, new):
    """Per comparison and rule, over all β, recurrence rates and measures (ASYM left out, since it is zero by construction
    for averaged plots): how much the AUC moved, and how often a band that excluded 0.5 stopped or started doing so."""
    key = ['comparison', 'rule', 'k', 'diss', 'metric']
    a, b = (pd.concat([T['separation_P1'], T['separation_P5']]) for T in (old, new))
    m = a.merge(b, on=key, suffixes=('_old', '_new'))
    m = m[m.beta_old.notna() & (m.metric != 'ASYM')]
    move = (m.auc_new - m.auc_old).abs()
    sep_old, sep_new = ((m[f'lo_{s}'] > .5) | (m[f'hi_{s}'] < .5) for s in ('old', 'new'))
    flip = sep_old & sep_new & ((m.auc_old - .5) * (m.auc_new - .5) < 0)
    f = m.assign(move=move, old=sep_old, new=sep_new, lost=sep_old & ~sep_new, gained=~sep_old & sep_new, flip=flip)
    g = f.groupby(['comparison', 'rule'])
    return pd.DataFrame({'median change': g.move.median(), '95th percentile': g.move.quantile(.95), 'separates, averaged': g.old.mean(),
                         'separates, two directions': g.new.mean(), 'lost': g.lost.mean(), 'gained': g.gained.mean(), 'sign flipped': g.flip.mean()})


def sensitivity(T):
    """Median correlation of each variant's curve over the dissimilarities with the baseline curve, matching the low, middle and
    high recurrence rate of each window size."""
    s = T['separation_S'].copy()
    s[['variant', 'base']] = s.comparison.str.extract(r'^S (\S+) (.*)$')
    s['level'] = s.groupby('variant').k.transform(lambda k: k.rank(method='dense')).astype(int)
    base = pd.concat([T['separation_P1'], T['separation_P5']])
    base = base[base.k.isin([3, 6, 12])].assign(level=lambda f: f.k.map({3: 1, 6: 2, 12: 3}))
    key = ['rule', 'level', 'diss', 'metric']
    m = s.merge(base, left_on=['base', *key], right_on=['comparison', *key], suffixes=('', '_b'))
    m = m[m.metric.isin([*LINES, 'RR', 'ASYM'])]
    r = pd.Series({k: np.corrcoef(g.auc, g.auc_b)[0, 1] for k, g in m.groupby(['variant', 'base', 'rule', 'level', 'metric'])
                   if g.auc.std() > 1e-6 and g.auc_b.std() > 1e-6})
    return r.groupby(level=0).median()
