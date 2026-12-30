"""Tables used by the notebook. No torch needed."""
import numpy as np
import pandas as pd

from geobench import stats
from rawseries import spec

LAGS = 63          # neighbouring windows share up to 62 days, so daily losses stay correlated for that long
SHOWN = [*spec.INPUTS, *spec.SHUFFLED]


def load(path):
    """One of the saved result files."""
    return pd.read_csv(path, dtype={'fold': str})


def add_loss(df):
    return df.assign(loss=stats.log_loss(df.y.to_numpy(float), df.p.to_numpy(float)))


def relative(df, unit, average_over=()):
    """Mean log-loss divided by HAR only. `unit`: one row per value. `average_over`: averaged with equal weight."""
    keys = [*unit, *average_over]
    loss = df.groupby([*keys, 'input']).loss.mean().unstack('input')
    rel = loss.div(loss['HAR only'], axis=0).drop(columns='HAR only')
    return rel.groupby(unit, sort=False).mean() if average_over else rel


def compare(df, by, days, inputs, reference, lags=LAGS):
    """Diebold-Mariano test of each input against `reference` for every group in `by`, Holm over `inputs`."""
    rows = []
    for key, g in df[df.input.isin([*inputs, reference])].groupby(by, sort=False):
        wide = g.pivot(index=days, columns='input', values='loss').sort_index()
        res = [stats.dm_test((wide[a] - wide[reference]).to_numpy(), lags) for a in inputs]
        for a, (t, _), p in zip(inputs, res, stats.holm([p for _, p in res])):
            rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,))) |
                        dict(input=a, diff=(wide[a] - wide[reference]).mean(), t=t, p=p,
                             better=p < .05 and t < 0, worse=p < .05 and t > 0))
    return pd.DataFrame(rows)


def verdicts(tests):
    """The rule fixed in plan.md: interval over indices excludes zero, significant in at least half, none opposite."""
    rows = []
    for (task, name), g in tests.groupby(['task', 'input'], sort=False):
        low, high = stats.bootstrap_mean_ci(g['diff'])
        b, w, half = int(g.better.sum()), int(g.worse.sum()), len(g) / 2
        verdict = 'better' if high < 0 and b >= half and w == 0 else 'worse' if low > 0 and w >= half and b == 0 else 'no verdict'
        rows.append(dict(task=task, input=name, mean_diff=g['diff'].mean(), low=low, high=high,
                         indices_better=b, indices_worse=w, verdict=verdict))
    return pd.DataFrame(rows).set_index(['task', 'input'])


def aucs(df, unit):
    return df.groupby([*unit, 'input'])[['y', 'p']].apply(lambda g: stats.auc(g.y, g.p)).unstack('input')
