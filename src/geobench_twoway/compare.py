"""Score the averaged and the two-direction benchmark runs with the same code, and compare them day by day.
The scoring rules are those of the notebooks in studies/geometry_benchmark."""
from pathlib import Path

import numpy as np
import pandas as pd

from geobench import arms, sim, stats

HAR, CONTROL = 'HAR only (logistic)', 'Shuffled (control) · global'
RAW, LOG = 'Euclidean (raw) · global', 'Euclidean (log) · global'
ARMS = [f'{d} · {t}' for t in arms.THRESHOLDS for d in arms.DISSIMILARITIES] + [CONTROL]
BETA = [a for a in ARMS if a.startswith('β')]
CONDITIONS = [c['name'] for c in sim.CONDITIONS]
FACTOR = {c['name']: c['factor'] for c in sim.CONDITIONS}


def load(folder, pattern):
    """All cached runs in a folder, with the daily log-loss of every arm."""
    p = pd.concat([pd.read_pickle(f)['probs'] for f in sorted(Path(folder).glob(pattern))], ignore_index=True)
    p['loss'] = stats.log_loss(p.y.to_numpy(), p.p.to_numpy())
    p['arm'] = np.where(p.threshold == 'none', 'HAR only', p.dissimilarity + ' · ' + p.threshold)
    return p


def wide(g, index):
    return g.pivot_table(index=index, columns='arm', values='loss')


def _dm(w, names, ref):
    res = [stats.dm_test((w[a] - w[ref]).to_numpy()) for a in names]
    adj = stats.holm([p for _, p in res])
    return [((p < .05) & (s < 0), (p < .05) & (s > 0)) for (s, _), p in zip(res, adj)]


def sim_relative(p):
    """Mean log-loss divided by HAR only: arms in rows, (reader, condition) in columns."""
    m = p.groupby(['reader', 'condition', 'arm']).loss.mean()
    har = m.xs((HAR, 'HAR only'), level=['reader', 'arm'])
    return m.drop(HAR, level='reader').unstack('arm').div(har, level='condition', axis=0)[ARMS].T


def sim_hypotheses(p):
    """Counts of significantly better and worse comparisons for H1, H2 and H3 (Holm, 5%)."""
    groups = {k: wide(g, ['series', 'i']) for k, g in p[p.reader != HAR].groupby(['reader', 'condition'])}

    def score(names, ref, factor):
        r = [x for (_, c), w in groups.items() if FACTOR[c] == factor for x in _dm(w, names, ref)]
        return f'{sum(bool(a) for a, _ in r)} better, {sum(bool(b) for _, b in r)} worse, of {len(r)}'

    low = [LOG, 'β = 0.5 · global', 'β = 1 · global']
    out = {'H1 noise: β 4, 5 against raw E': score(['β = 4 · global', 'β = 5 · global'], RAW, 'noise'),
           'H2 jumps: log-E, β 0.5, 1 against raw E': score(low, RAW, 'jumps'),
           'H2 arms on clean data': score(low, RAW, 'clean')}
    for d in arms.DISSIMILARITIES:
        for f in ('clean', 'jumps', 'noise', 'combined'):
            out[f'H3 {f}: FAN against global, {d}'] = score([f'{d} · FAN'], f'{d} · global', f)
    return pd.Series(out)


def confidence_sets(p, unit, index):
    """In how many units (conditions or markets) each arm cannot be told apart from the best (10% level)."""
    rows = [dict(zip(['task', 'reader', unit, 'arm', 'member'], [*k, a, m]))
            for k, g in p[p.reader != HAR].groupby(['task', 'reader', unit])
            for a, m in zip(ARMS, stats.mcs(wide(g, index)[ARMS].to_numpy()))]
    return pd.DataFrame(rows).groupby(['arm', 'task', 'reader']).member.sum().unstack(['task', 'reader']).loc[ARMS]


def dev_relative(p):
    """Per task and reader: loss / HAR (folds, then markets averaged equally), its bootstrap interval, and the AUC."""
    f = p.groupby(['task', 'reader', 'arm', 'symbol', 'fold']).loss.mean()
    har = f.xs((HAR, 'HAR only'), level=['reader', 'arm'])
    aucs = p.groupby(['task', 'reader', 'arm', 'symbol', 'fold'])[['y', 'p']].apply(lambda g: stats.auc(g.y, g.p))
    out = {}
    for (task, reader), g in f.drop(HAR, level='reader').groupby(['task', 'reader']):
        rel = (g.droplevel(['task', 'reader']) / har.xs(task)).groupby(['arm', 'symbol']).mean().unstack('symbol').loc[ARMS]
        ci = np.array([stats.bootstrap_mean_ci(v) for v in rel.to_numpy()])
        auc = aucs.xs((task, reader), level=['task', 'reader']).groupby('arm').mean().loc[ARMS]
        out[task, reader] = pd.DataFrame({'loss / HAR': rel.mean(axis=1), 'low': ci[:, 0], 'high': ci[:, 1], 'AUC': auc})
    return pd.concat(out, names=['task', 'reader'])


def dev_decisions(p):
    """The plan's decision rule for every arm against raw and log-Euclidean with a global threshold."""
    rows = []
    for (task, reader), g in p[p.reader != HAR].groupby(['task', 'reader']):
        ws = {s: wide(gs, ['fold', 'i']) for s, gs in g.groupby('symbol')}
        for ref in (RAW, LOG):
            names = [a for a in ARMS if a not in (ref, CONTROL)]
            sig = np.array([_dm(w, names, ref) for w in ws.values()], bool)
            for i, a in enumerate(names):
                diff = np.array([(w[a] - w[ref]).mean() for w in ws.values()])
                lo, hi = stats.bootstrap_mean_ci(diff)
                b, c = sig[:, i].sum(axis=0)
                rows.append(dict(task=task, reader=reader, reference=ref, arm=a, mean_diff=diff.mean(), low=lo, high=hi, better=b, worse=c,
                                 verdict='beats' if hi < 0 and b >= 4 and c == 0 else 'loses' if lo > 0 and c >= 4 and b == 0 else '–'))
    return pd.DataFrame(rows)


def head_to_head(old, new, unit, index):
    """Two directions against averaged, same arm, reader, seeds and days. Holm over the 12 β arms within a unit.
    `diff` is the change in mean log-loss divided by HAR only; negative means keeping both directions is better."""
    rows = []
    har = new[new.arm == 'HAR only'].groupby(['task', unit]).loss.mean()
    for k, g in new[new.reader != HAR].groupby(['task', 'reader', unit]):
        a, b = wide(old[(old.task == k[0]) & (old.reader == k[1]) & (old[unit] == k[2])], index), wide(g, index)
        assert a.index.equals(b.index)
        d = b[BETA] - a[BETA]
        res = [stats.dm_test(d[x].to_numpy()) for x in BETA]
        for x, (s, _), p in zip(BETA, res, stats.holm([p for _, p in res])):
            rows.append(dict(zip(['task', 'reader', unit], k), arm=x, diff=d[x].mean() / har[k[0], k[2]],
                             better=bool(p < .05 and s < 0), worse=bool(p < .05 and s > 0)))
    return pd.DataFrame(rows)


def reference_gap(old, new):
    """Largest change in probability for the arms that do not use β: a check that the two runs are comparable."""
    key = [c for c in ('condition', 'symbol', 'fold', 'task', 'reader', 'arm', 'series', 'i') if c in new]
    m = old[~old.arm.isin(BETA)].merge(new[~new.arm.isin(BETA)], on=key, suffixes=('_old', '_new'))
    assert len(m) == (~new.arm.isin(BETA)).sum()
    return (m.p_old - m.p_new).abs().groupby(m.reader).max()


def main(old, new, out):
    """Write every comparison table. `old` and `new` are folders with phase_a/ and phase_b/ caches."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gaps = {}
    for part, sub, pattern, unit, index in (('sim', 'phase_a', 'shape_cond*.pkl', 'condition', ['series', 'i']),
                                            ('dev', 'phase_b', 'dev_*.pkl', 'symbol', ['fold', 'i'])):
        runs = {'averaged': load(Path(old) / sub, pattern), 'two directions': load(Path(new) / sub, pattern)}
        gaps[part] = reference_gap(*runs.values())
        both = lambda fn: pd.concat({k: fn(p) for k, p in runs.items()}, names=['run'])
        if part == 'sim':
            both(lambda p: sim_relative(p).stack(['reader', 'condition']).rename('loss')).to_csv(out / 'sim_relative_loss.csv')
            pd.DataFrame({k: sim_hypotheses(p) for k, p in runs.items()}).rename_axis('hypothesis').to_csv(out / 'sim_hypotheses.csv')
        else:
            both(dev_relative).to_csv(out / 'dev_relative_loss.csv')
            both(dev_decisions).reset_index('run').to_csv(out / 'dev_decisions.csv', index=False)
        both(lambda p: confidence_sets(p, unit, index).stack(['task', 'reader']).rename('units')).to_csv(out / f'{part}_confidence_sets.csv')
        head_to_head(*runs.values(), unit, index).to_csv(out / f'{part}_head_to_head.csv', index=False)
    pd.DataFrame(gaps).rename_axis('reader').to_csv(out / 'reference_gap.csv')


if __name__ == '__main__':
    import sys
    main(*sys.argv[1:4])
