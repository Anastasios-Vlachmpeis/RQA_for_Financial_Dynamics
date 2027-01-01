"""Tables and figures from the saved scores.  python make_results.py"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from evaluate import *
HERE = Path(__file__).resolve().parent
RULES = json.load(open(HERE / "rules_fixed_before_final_run.json"))
P, STRONG, NEUTRAL = RULES["plot_score"], RULES["strongest_check_for_picking"], RULES["neutral_check_for_picking"]
C1, C2 = RULES["checks_for_spotting"]


def tables(which):
    d = pd.read_csv(HERE / f"results/{which}_scores.csv.gz")
    d["nothing"] = 0.0
    real = add_combined(d[d.fill.isin(REAL_FILLS)], P, STRONG, ["cell", "patient", "gap"], "plot + check")
    one = add_combined(d[d.fill == BEST_FILL], C1, C2, ["cell", "patient"], "two checks")
    one = add_combined(one, P, "two checks", ["cell", "patient"], "plot + two checks")
    scores = [c for c in d if c.startswith(("plot", "check"))]
    pick = pick_agreement(real, scores + ["plot + check", "nothing"])
    spot = spot_bad_gaps(one, scores + ["two checks", "plot + two checks", "nothing"])
    err = error_of_pick(d, scores)
    always = "always " + BEST_FILL
    parts = {
        "picking: plot works": compare(pick, P, "nothing"),
        "picking: plot against neutral check": compare(pick, P, NEUTRAL),
        "picking: plot against strongest check": compare(pick, P, STRONG),
        "picking: plot adds to strongest check": compare(pick, "plot + check", STRONG),
        "picking: error of plot's pick against always 8 closest": compare(err, P, always),
        "spotting: plot works": compare(spot, P, "nothing"),
        "spotting: plot against two checks": compare(spot, P, "two checks"),
        "spotting: plot adds to two checks": compare(spot, "plot + two checks", "two checks"),
    }
    out = pd.concat({k: v for k, v in parts.items()}, names=["question"]).reset_index(level=0)
    out = out.rename(columns={"plot": "first", "check": "second"})
    wide = {n: t.drop(columns="nothing", errors="ignore").groupby(level=0).mean().T for n, t in
            {"agreement, picking a fill": pick, "agreement, spotting bad gaps": spot, "error of the pick": err}.items()}
    return d, out, pd.concat(wide, names=["table", "score"]), pick, spot


def verdicts(t):
    g = lambda q: t[t.question == q]
    adds = lambda q: bool((g(q).low > 0).sum() >= 3 and not (g(q).high < 0).any())
    return {
        "picking: plot works": bool((g("picking: plot works").low > 0.5).sum() >= 3),
        "picking: plot adds to strongest check": adds("picking: plot adds to strongest check"),
        "picking: practical gain": bool((g("picking: error of plot's pick against always 8 closest").high < 0).sum() >= 3),
        "spotting: plot works": bool((g("spotting: plot works").low > 0.2).sum() >= 3),
        "spotting: plot adds to two checks": adds("spotting: plot adds to two checks"),
    }


def figure(pick, spot, which):
    show = [(pick, "Ranking the five fills of one gap", [(P, "Recurrence plot: unbroken lines"),
             (P.replace("unbroken lines", "usual RR, DET, LAM, ENTR"), "Recurrence plot: usual RR, DET, LAM, ENTR"),
             (STRONG, "No plot: agrees with the 8 closest"), (NEUTRAL, "No plot: distance to closest stretch"), ("check: usual size and roughness", "No plot: usual size and roughness")]),
            (spot, "Finding which gaps were filled badly", [(P, "Recurrence plot: unbroken lines"),
             (P.replace("unbroken lines", "usual RR, DET, LAM, ENTR"), "Recurrence plot: usual RR, DET, LAM, ENTR"),
             (C2, "No plot: 8 closest agree with each other"), (C1, "No plot: distance to closest stretch"), ("plot + two checks", "Unbroken lines + both checks")])]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
    cells = list(pick.index.get_level_values(0).unique())
    marks = dict(zip(cells, "osD^"))
    for a, (t, title, items) in zip(ax, show):
        for i, (s, label) in enumerate(items):
            col = "#2a78d6" if s.startswith("plot: ") else "#7a7a78" if s.startswith("check") else "#1baf7a"
            for k, c in enumerate(cells):
                v = t.loc[c, s]; h = 1.96 * v.std() / len(v)**.5
                a.errorbar(v.mean(), -i + (1.5 - k) * 0.17, xerr=h, fmt=marks[c], color=col, ms=5, lw=1.2)
        a.set_yticks(range(0, -len(items), -1), [l for _, l in items])
        a.axvline(0, color="0.6", lw=0.8); a.set_xlim(-0.35, 1); a.set_title(title, loc="left", fontsize=11)
        a.set_xlabel("agreement with the real error (1 = perfect, 0 = useless)")
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="x", color="0.92"); a.set_axisbelow(True)
    ax[1].legend([plt.Line2D([], [], marker=marks[c], color="0.3", ls="") for c in cells], cells, frameon=False, fontsize=8, loc="lower left")
    fig.savefig(HERE / f"results/{which}_agreement.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    allv = {}
    for which in ("development", "untouched"):
        if not (HERE / f"results/{which}_scores.csv.gz").exists(): continue
        d, t, w, pick, spot = tables(which)
        t.to_csv(HERE / f"results/{which}_comparisons.csv", index=False, float_format="%.4f")
        w.to_csv(HERE / f"results/{which}_all_scores.csv", float_format="%.4f")
        figure(pick, spot, which); allv[which] = verdicts(t)
    json.dump(allv, open(HERE / "results/verdicts.json", "w"), indent=1)
    print(json.dumps(allv, indent=1))
