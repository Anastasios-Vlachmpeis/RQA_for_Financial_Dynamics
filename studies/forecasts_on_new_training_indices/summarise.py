"""Tables of all four approaches. Used by compare_all_approaches.ipynb."""
import numpy as np
import pandas as pd

import forecast_setup as fs
from harrqa.stats import boot_ci, dm_hln, holm

DAY = ['symbol', 'year', 'date']
NEW = [s for s in fs.SYMBOLS if s not in fs.ALREADY_USED]


def one_loss_per_day(frame, loss='qlike'):
    """Daily loss of one model, averaged over its seeds."""
    return frame.groupby(DAY, observed=True)[loss].mean()


def change(model, reference):
    """Percent change in loss against a reference for each index: blocks averaged within an index. Negative is better."""
    both = pd.concat({'a': model, 'b': reference}, axis=1)
    assert both.notna().all().all(), 'models are scored on different days'
    block = both.groupby(['symbol', 'year'], observed=True).mean()
    return (100 * (block.a / block.b - 1)).groupby('symbol', observed=True).mean()


def row(model, reference, h=1):
    """Mean change with its 95% interval over indices, the six new indices alone, and daily tests in each index."""
    c = change(model, reference)
    low, high = boot_ci(c)
    tests = {s: dm_hln((model[s] - reference[s]).to_numpy(), h) for s in fs.SYMBOLS}
    small = np.asarray(holm([tests[s][1] for s in fs.SYMBOLS])) < 0.05
    sign = np.array([tests[s][0] for s in fs.SYMBOLS])
    return {'change %': c.mean(), 'low': low, 'high': high, 'six new %': c[NEW].mean(), 'indices better': int((c < 0).sum()),
            'clearly better': int((small & (sign < 0)).sum()), 'clearly worse': int((small & (sign > 0)).sum())}


def verdict(t):
    """The four conditions set before the runs: better than the baseline, better than shuffled, better on the six new
    indices alone, and clearly worse in none. Columns of the comparison with the shuffled control end in ' s'."""
    return ((t['high'] < 0) & (t['high s'] < 0) & (t['six new %'] < 0) & (t['clearly worse'] == 0)).map({True: 'yes', False: 'no'})


def with_shuffled(model, reference, shuffled, h=1):
    against = row(model, shuffled, h)
    return row(model, reference, h) | {'vs shuffled %': against['change %'], 'low s': against['low'], 'high s': against['high']}


def rqa_table(frame, h=1, loss='qlike'):
    f = frame[frame.h == h]
    key = ['baseline', 'measures', 'plot', 'version', 'days']
    base = {b: one_loss_per_day(g, loss) for b, g in f[f.kind == 'baseline'].groupby('baseline', observed=True)}
    stats = {b: one_loss_per_day(g, loss) for b, g in f[f.kind == 'window statistics'].groupby('baseline', observed=True)}
    part = {k: dict(list(f[f.kind == k].groupby(key, observed=True))) for k in
            ('real', 'shuffled', 'days shuffled inside the window', 'window statistics + real')}
    rows = []
    for k, g in part['real'].items():
        model = one_loss_per_day(g, loss)
        r = dict(zip(key, k)) | with_shuffled(model, base[k[0]], one_loss_per_day(part['shuffled'][k], loss), h)
        r['vs days shuffled inside %'] = change(model, one_loss_per_day(part['days shuffled inside the window'][k], loss)).mean()
        if k in part['window statistics + real']:
            r['on top of window statistics %'] = change(one_loss_per_day(part['window statistics + real'][k], loss), stats[k[0]]).mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    return t.assign(helps=verdict(t))


def baseline_table(frame, h=1, loss='qlike'):
    f = frame[(frame.h == h) & frame.kind.isin(['baseline', 'window statistics'])]
    har = one_loss_per_day(f[(f.baseline == 'HAR') & (f.kind == 'baseline')], loss)
    return pd.DataFrame([{'model': b + (' + window statistics' if k != 'baseline' else '')} | row(one_loss_per_day(g, loss), har, h)
                         for (b, k), g in f.groupby(['baseline', 'kind'], observed=True)]).sort_values('change %')


def cnn_table(frame, rqa, setting, loss='qlike'):
    """with HAR: against HAR. without HAR: against a constant forecast, and HAR for scale."""
    f = frame[frame.setting == setting]
    b = rqa[(rqa.h == 1) & (rqa.kind == 'baseline')]
    har = one_loss_per_day(b[b.baseline == 'HAR'], loss)
    reference = har if setting == 'with HAR' else one_loss_per_day(f[f['plot'].str.startswith('constant')], loss)
    f = f[~f['plot'].str.startswith('constant')]
    shuffled = {k: one_loss_per_day(g, loss) for k, g in f[f.shuffled].groupby(['plot', 'version'], observed=True)}
    rows = []
    for (plot, version), g in f[~f.shuffled].groupby(['plot', 'version'], observed=True):
        s = shuffled.get((plot, version), shuffled['β = 1', version] if version != 'no β' else shuffled['Euclidean (log)', 'no β'])
        rows.append({'plot': plot, 'version': version} | with_shuffled(one_loss_per_day(g, loss), reference, s)
                    | {'vs HAR %': change(one_loss_per_day(g, loss), har).mean()})
    t = pd.DataFrame(rows)
    controls = pd.DataFrame([{'plot': p + ', shuffled', 'version': v} | row(s, reference) | {'vs HAR %': change(s, har).mean()}
                             for (p, v), s in shuffled.items()])
    return pd.concat([t.assign(helps=verdict(t)), controls], ignore_index=True)


def learned_table(frame, rqa, setting, loss='qlike'):
    """with HAR: against HAR. without HAR: against yesterday's value times a constant. Shuffled control: same β version."""
    b = rqa[(rqa.h == 1) & (rqa.kind == 'baseline')]
    get = lambda name: one_loss_per_day(b[b.baseline == name], loss)
    har = get('HAR')
    reference, constant = (har, get('HAR times a constant')) if setting == 'with_har' else (get('yesterday times a constant'),) * 2
    key = ['arm', 'version']
    shuffled = {k: one_loss_per_day(g, loss) for k, g in frame[frame.shuffled].groupby(key, observed=True)}
    by_version = {v: s for (_, v), s in shuffled.items()}
    rows = []
    for (arm, version), g in frame[~frame.shuffled].groupby(key, observed=True):
        model = one_loss_per_day(g, loss)
        s = shuffled.get((arm, version), by_version.get(version, by_version['two-direction']))
        rows.append({'network': arm, 'version': version} | with_shuffled(model, reference, s)
                    | {'vs constant %': change(model, constant).mean(), 'vs HAR %': change(model, har).mean()})
    t = pd.DataFrame(rows)
    controls = pd.DataFrame([{'network': a + ', shuffled', 'version': v} | row(s, reference)
                             | {'vs constant %': change(s, constant).mean(), 'vs HAR %': change(s, har).mean()}
                             for (a, v), s in shuffled.items()])
    return pd.concat([t.assign(helps=verdict(t)), controls], ignore_index=True)


def spread_over_seeds(frame, reference, key):
    """Change against the reference for each seed on its own: shows how much is training noise."""
    out = {k: change(one_loss_per_day(g), reference).mean() for k, g in frame.groupby([*key, 'seed'], observed=True)}
    return pd.Series(out).rename_axis([*key, 'seed']).unstack('seed')
