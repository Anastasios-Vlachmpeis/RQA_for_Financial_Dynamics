"""Fresh test of the noise rule, with slow, mixed and fast volatility.

Run best_beta_with_known_levels.py large first."""

import pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulation import NOISE_SEED, NOISE_WORLDS, OUT
from noise_rule import simulated_series, first_noise_rule, estimate_beta, carry_over

BETA_GRID = np.arange(-1, 4.01, 0.5)
VOLATILITY_MOVES = [
    "step",
    0.98,
    0.95,
    0.97,
    (0.99, 0.7, 0.2),
    (0.995, 0.8, 0.3),
    (0.99, 0.5, 0.5),
    0.8,
    "iid",
]


def estimate_group(a):
    w, k, g = a
    x = simulated_series(np.random.default_rng([20, NOISE_SEED[w], k, g]), w, VOLATILITY_MOVES[k])
    e, se, _, nan = estimate_beta(x, B=100)
    c = carry_over(x)
    return (*a, first_noise_rule(x), e, se, c, bool(c < 0.85 or se > 0.5 or (not np.isfinite(e))))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as e:
        R = list(
            e.map(
                estimate_group,
                [(w, k, g) for k in range(9) for w in NOISE_WORLDS for g in range(12)],
                chunksize=4,
            )
        )
    G = pickle.load(open(OUT / "best_beta_large_moves.pkl", "rb"))
    rd = lambda v: np.clip(np.round(np.array(v, float) * 2) / 2, -1, 4)
    A = {v: np.array([G[w, 0][v].mean(0) for w in NOISE_WORLDS]) for v in ("sym", "asym")}
    for k in range(9):
        q = [[r for r in R if r[0] == w and r[1] == k] for w in NOISE_WORLDS]
        dec = [sum((r[7] for r in z)) for z in q]
        print(
            "\n",
            VOLATILITY_MOVES[k],
            "declined",
            dec,
            "/12 | raw median new",
            [round(float(np.median([r[4] for r in z])), 2) for z in q],
            "sd",
            [round(float(np.std([r[4] for r in z])), 2) for z in q],
            "old",
            [round(float(np.median([r[3] for r in z])), 2) for z in q],
        )
        if k < 6:
            for v, a in A.items():
                best = BETA_GRID[a.argmax(1)]
                L = a.max(1, keepdims=True) - a
                for nm, j in (("new", 4), ("old", 3)):
                    p = [rd([r[j] for r in z if nm == "old" or not r[7]]) for z in q]
                    m = [float(np.median(y)) if len(y) else None for y in p]
                    fd = sum((y is not None and abs(y - b) <= 0.5 for y, b in zip(m, best)))
                    l = np.mean(
                        [L[i][np.searchsorted(BETA_GRID, y)].mean() for i, y in enumerate(p) if len(y)]
                    )
                    print(
                        "  ",
                        v,
                        nm,
                        "median",
                        m,
                        "found",
                        fd,
                        "loss",
                        l.round(5),
                        "fixed",
                        L.mean(0).min().round(5),
                        (
                            (
                                "PASS"
                                if fd >= 3 and l < L.mean(0).min() and (nm == "old" or max(dec) <= 3)
                                else "FAIL"
                            )
                            if k < 4
                            else ""
                        ),
                    )
        else:
            print("   declines", "PASS" if min(dec) >= 10 else "FAIL")
