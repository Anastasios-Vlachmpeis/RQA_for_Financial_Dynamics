"""Do the scores agree with the real error? Three questions, one number per patient for each:

pick a fill        rank agreement (Spearman) between score and real error over the fills of ONE gap, averaged over gaps
error of the pick  real error if the best-scoring of the five real fills is used in every gap
spot bad gaps      rank agreement between score and real error over the gaps, for ONE fill (average of 8 closest)

Agreement is +1 if the score orders the fills (or gaps) exactly from best to worst and 0 if it is useless.
"""
import numpy as np, pandas as pd
from scipy import stats
from fills_and_scores import REAL_FILLS

BEST_FILL = "average of 8 closest"


def agreement(d, scores, by):
    """Mean within-group Spearman correlation of each score with minus the error, per patient and cell."""
    r = d[["cell", "patient", "gap"]].copy()
    g = [d[k] for k in by]
    cols = {}
    e = (-d.error).groupby(g).rank()
    e -= e.groupby(g).transform("mean")
    for s in scores:
        v = d[s].round(9).groupby(g).rank(); v -= v.groupby(g).transform("mean")
        den = np.sqrt((v**2).groupby(g).sum() * (e**2).groupby(g).sum())
        cols[s] = ((v * e).groupby(g).sum() / den.where(den > 0)).fillna(0)
    return pd.DataFrame(cols).groupby(["cell", "patient"]).mean()


def pick_agreement(d, scores, real_only=True):
    return agreement(d[d.fill.isin(REAL_FILLS)] if real_only else d, scores, ["cell", "patient", "gap"])


def error_of_pick(d, scores):
    d = d[d.fill.isin(REAL_FILLS)]
    k = ["cell", "patient", "gap"]
    out = {s: d.loc[d.groupby(k)[s].idxmax()].groupby(k[:2]).error.mean() for s in scores}
    out["always " + BEST_FILL] = d[d.fill == BEST_FILL].groupby(k[:2]).error.mean()
    out["best possible pick"] = d.groupby(k).error.min().groupby(level=[0, 1]).mean()
    return pd.DataFrame(out)


def spot_bad_gaps(d, scores):
    return agreement(d[d.fill == BEST_FILL], scores, ["cell", "patient"])


def compare(t, a, b):
    """Mean of a minus b over patients with a 95 % interval, per cell."""
    rows = []
    for cell, x in (t[a] - t[b]).groupby(level=0):
        h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x)**.5
        rows.append(dict(cell=cell, plot=t[a][cell].mean(), check=t[b][cell].mean(), difference=x.mean(),
                         low=x.mean() - h, high=x.mean() + h, patients_better=int((x > 0).sum()), patients=len(x)))
    return pd.DataFrame(rows)


def add_combined(d, plot, check, by, name):
    """Average of the two scores' ranks within a group: does the plot add anything to the check?"""
    g = [d[k] for k in by]
    d = d.copy()
    d[name] = d[plot].round(9).groupby(g).rank() + d[check].round(9).groupby(g).rank()
    return d
