"""Which beta separates true pairs best, and is it the one noise theory predicts?

Run: python best_beta_with_known_levels.py small   (or: large)
Pass, per plot version: best beta within 0.5 of theory in 3 of 4 kinds of noise, and best minus worst AUC of at
least 0.02 in 3 of 4 kinds of noise."""

import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulation import (
    NOISE_SEED,
    BETA_GRID,
    HERE,
    NOISE_WORLDS,
    OUT,
    PREDICTED_BETA,
    level_value,
    noisy_windows,
    score_every_beta,
)

tag = sys.argv[1] if len(sys.argv) > 1 else "large"
P = json.load(open(HERE / f"{tag}_volatility_moves.json"))
pred = {**PREDICTED_BETA}


def score_batch(a):
    w, h, i = a
    rng = np.random.default_rng([2, NOISE_SEED[w], h, i])
    n = 250
    phi = P["phi"][w] / (4 if h else 1)
    s, x, r = noisy_windows(rng, w, n, P["L"], P["mv"], phi)
    return (a, score_every_beta(s, x, level_value(s, P["L"]) if not h else None, full=not h), r)


if __name__ == "__main__":
    jobs = [(w, 0, i) for w in NOISE_WORLDS for i in range(12)] + [
        (w, 1, i) for w in NOISE_WORLDS for i in range(6)
    ]
    with ProcessPoolExecutor(4) as e:
        R = list(e.map(score_batch, jobs))
    out = {}
    rng = np.random.default_rng(4)
    for h in (0, 1):
        for w in NOISE_WORLDS:
            K = [c for (w2, h2, _), c, _ in R if (w2, h2) == (w, h)]
            C = {n: np.vstack([k[n] for k in K]) for n in K[0]}
            out[w, h] = C
            print(
                f"\n{w} noise, predicted {pred[w]} {('quarter noise' if h else '')} windows {len(C['sym'])} redrawn {np.mean([r for (w2, h2, _), _, r in R if (w2, h2) == (w, h)]):.4f}"
            )
            for n, v in C.items():
                m = v.mean(0)
                bs = (
                    [BETA_GRID[v[rng.integers(0, len(v), len(v))].mean(0).argmax()] for _ in range(300)]
                    if "10" not in n
                    else []
                )
                print(
                    f"{n:9s}",
                    m.round(4),
                    "best",
                    BETA_GRID[m.argmax()],
                    "boot",
                    np.quantile(bs, [0.025, 0.975]) if bs else "",
                    "range",
                    round(np.ptp(m), 4),
                )
    pickle.dump(out, open(OUT / f"best_beta_{tag}_moves.pkl", "wb"))
    for v in ("sym", "asym"):
        b = {w: BETA_GRID[out[w, 0][v].mean(0).argmax()] for w in NOISE_WORLDS}
        near = sum((abs(b[w] - pred[w]) <= 0.5 for w in NOISE_WORLDS))
        big = sum((np.ptp(out[w, 0][v].mean(0)) >= 0.02 for w in NOISE_WORLDS))
        print("\nRESULT", v, b, "near", near, "range ok", big, "PASS" if near >= 3 and big >= 3 else "FAIL")
