"""Tables from the daily losses: relative losses, paired DM tests with Holm, pooled verdicts, Model Confidence Sets.
Run: python -m harrqa.summarise <daily.pkl.gz> <out_dir>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from harrqa import stats

LOSSES = ('qlike', 'mse')
ALPHA, MCS_ALPHA = 0.05, 0.10
MIN_BETTER = 4                       # of 8 markets
CONTROL_TYPES = ('vs time-shuffled', 'vs window-shuffled', 'beyond stats')


def comparisons(models):
    """(A, B, type, baseline, pair): A is the richer model, a negative difference favours A."""
    m = models.drop_duplicates('model').set_index('model')
    out = []
    for b in ('HAR-CJ', 'SHAR'):
        out.append((b, 'HAR', 'baseline vs HAR', b, ''))
    for b in m.loc[m.kind == 'baseline'].index:
        out.append((f'{b} + stats', b, 'stats vs baseline', b, ''))
    for name, r in m.loc[m.kind == 'pair'].iterrows():
        b, p = r.baseline, r.pair
        out += [(name, b, 'adds to baseline', b, p),
                (name, f'{b} + {p} (time-shuffled)', 'vs time-shuffled', b, p),
                (name, f'{b} + {p} (window-shuffled)', 'vs window-shuffled', b, p),
                (f'{b} + stats + {p}', f'{b} + stats', 'beyond stats', b, p)]
    return out


def tests(daily):
    comps = comparisons(daily[['model', 'baseline', 'kind', 'pair']])
    rows = []
    for (sym, h), g in daily.groupby(['symbol', 'h']):
        for loss in LOSSES:
            L = g.pivot(index='i', columns='model', values=loss)
            for a, b, ctype, base, pair in comps:
                d = (L[a] - L[b]).to_numpy()
                stat, p = stats.dm_hln(d, h)
                rows.append(dict(symbol=sym, h=h, loss=loss, A=a, B=b, type=ctype, baseline=base, pair=pair,
                                 rel=L[a].mean() / L[b].mean() - 1, dm=stat, p=p))
    t = pd.DataFrame(rows)
    t['p_holm'] = t.groupby(['symbol', 'h', 'loss', 'type']).p.transform(lambda p: stats.holm(p.to_numpy()))
    t['better'] = (t.p_holm < ALPHA) & (t.dm < 0)
    t['worse'] = (t.p_holm < ALPHA) & (t.dm > 0)
    return t


def pooled(t):
    rows = []
    for key, g in t.groupby(['h', 'loss', 'type', 'A', 'B', 'baseline', 'pair'], sort=False):
        lo, hi = stats.boot_ci(g.rel)
        rows.append(dict(zip(['h', 'loss', 'type', 'A', 'B', 'baseline', 'pair'], key),
                         rel=g.rel.mean(), lo=lo, hi=hi, markets=len(g),
                         better=int(g.better.sum()), worse=int(g.worse.sum())))
    p = pd.DataFrame(rows)
    p['passes'] = (p.hi < 0) & (p.better >= MIN_BETTER) & (p.worse == 0)
    p['ci_below_zero'] = p.hi < 0
    return p


def verdicts(p):
    """Per pair, baseline, horizon and loss: adds (full rule vs the baseline) and survives each control
    (pooled 95% interval below zero)."""
    rows = []
    q = p.loc[p.pair != '']
    for (h, loss, base, pair), g in q.groupby(['h', 'loss', 'baseline', 'pair']):
        g = g.set_index('type')
        r = dict(h=h, loss=loss, baseline=base, pair=pair, rel=g.loc['adds to baseline', 'rel'],
                 adds=bool(g.loc['adds to baseline', 'passes']))
        for c in CONTROL_TYPES:
            r[c] = bool(g.loc[c, 'ci_below_zero'])
        r['verdict'] = ('adds, survives controls' if r['adds'] and all(r[c] for c in CONTROL_TYPES)
                        else 'adds, fails a control' if r['adds'] else 'does not add')
        rows.append(r)
    return pd.DataFrame(rows)


def model_sets(daily):
    rows = []
    for (sym, h), g in daily.groupby(['symbol', 'h']):
        for loss in LOSSES:
            L = g.pivot(index='i', columns='model', values=loss)
            keep = stats.mcs(L.to_numpy(), alpha=MCS_ALPHA)
            rows += [dict(symbol=sym, h=h, loss=loss, model=m, in_mcs=bool(k)) for m, k in zip(L.columns, keep)]
    return pd.DataFrame(rows)


def main(path, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    daily = pd.read_pickle(path)
    tag = Path(path).name.replace('daily_', '').replace('.pkl.gz', '')
    t = tests(daily); t.to_csv(out / f'tests_{tag}.csv', index=False)
    p = pooled(t); p.to_csv(out / f'pooled_{tag}.csv', index=False)
    if (p.pair != '').any():
        verdicts(p).to_csv(out / f'verdicts_{tag}.csv', index=False)
    s = model_sets(daily); s.to_csv(out / f'mcs_{tag}.csv', index=False)
    print(out)


if __name__ == '__main__':
    main(*sys.argv[1:3])
