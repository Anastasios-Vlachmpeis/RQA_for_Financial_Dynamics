"""Can beta be found without knowing the hidden levels?

Two ways: lowest nearest-neighbour forecast error, and the noise rule (earlier version).
It also compares each beta plot with Euclidean distance on the matching transform.
Run best_beta_with_known_levels.py large first."""

import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulation import (
    NOISE_SEED,
    BETA_GRID,
    EMBEDDING_M,
    HERE,
    NOISE_WORLDS,
    OUT,
    add_noise,
    beta_divergence,
    euclidean_transform,
    hidden_states,
    level_value,
)

P = json.load(open(HERE / "large_volatility_moves.json"))
T, K, EX, S0 = (1000, 25, 23, 250)
DISTANCES = ["sym", "asym", "rev", "euc"]
KC = (2 * np.arange(1, K + 1) - K - 1) / K**2


def crps(ref, y, row=None):
    """Forecast error of the neighbours' outcomes, on the log scale."""
    return np.abs(ref - y[:, None]).mean(1) - (np.sort(ref, 1) * KC).sum(1)


def score_series(a):
    w, i, sh = a
    rng = np.random.default_rng([3, NOISE_SEED[w], i])
    L = P["L"]
    phi = P["phi"]["gamma" if w == "gamma_random_days" else w]
    mu = level_value(
        rng.integers(0, L, (1, T)) if w == "gamma_random_days" else hidden_states(rng, 1, T, L, P["mv"]), L
    )[0]
    x = add_noise(rng, w, mu, phi).astype(float)
    red = 0
    while (x <= 0).any():
        b = x <= 0
        red += b.sum()
        x[b] = add_noise(rng, w, mu[b], phi)
    if sh:
        x = rng.permutation(x)
    lx = np.log(x)
    q = np.arange(S0, T - 1)
    r = np.arange(EMBEDDING_M - 1, T - 1)
    y = lx[q + 1]
    Y = lx[r + 1]
    inv = q[:, None] - r[None] < EX
    out = np.empty((len(DISTANCES), len(BETA_GRID)))
    for j, b in enumerate(BETA_GRID):
        F = beta_divergence(x[:, None], x[None], b).astype(np.float32)
        z = euclidean_transform(x, b)
        Eu = ((z[:, None] - z[None]) ** 2).astype(np.float32)

        def st(E):
            return sum((E[np.ix_(q - k, r - k)] for k in range(EMBEDDING_M)))

        A, Rv = (st(F), st(F.T))
        for k, Dm in enumerate((A + Rv, A, Rv, st(Eu))):
            Dm = Dm.copy()
            Dm[inv] = np.inf
            out[k, j] = crps(Y[np.argpartition(Dm, K - 1, 1)[:, :K]], y).mean()
    c = []
    for t in q[::5]:
        h = np.sort(lx[EMBEDDING_M : t - EX + 2])
        n = len(h)
        c.append(np.abs(h - lx[t + 1]).mean() - ((2 * np.arange(1, n + 1) - n - 1) * h).sum() / n**2)
    m4 = (x[:-3] + x[1:-2] + x[2:-1] + x[3:]) / 4
    dd = (x[2:-1] - x[1:-2]) ** 2
    return (a, out, np.mean(c), m4, dd, red)


def slope(m, dd):
    """Slope of log day-to-day variance on log level (first noise rule: beta = 2 - slope)."""
    o = np.argsort(m)
    b = np.array_split(o, 20)
    lx = [np.log(np.median(m[k])) for k in b]
    ly = [np.log(max(np.median(dd[k]), 1e-300)) for k in b]
    return np.polyfit(lx, ly, 1)[0]


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(w, i, 0) for w in NOISE_SEED for i in range(96)] + [
        (w, i, 1) for w in NOISE_WORLDS for i in range(24)
    ]
    with ProcessPoolExecutor(4) as e:
        R = list(e.map(score_series, jobs, chunksize=2))
    pickle.dump([(a, o, c, red) for a, o, c, _, _, red in R], open(OUT / "forecast_errors.pkl", "wb"))
    G = pickle.load(open(OUT / "best_beta_large_moves.pkl", "rb"))
    print("time", time.time() - t0)
    au = {(w, v): G[w, 0][v].mean(0) for w in NOISE_WORLDS for v in ("sym", "asym", "euc")}
    au.update({(w, "rev"): au[w, "asym"] for w in NOISE_WORLDS})
    ch = {}
    for w in NOISE_SEED:
        rr = [r for r in R if r[0][0] == w and (not r[0][2])]
        O = np.array([r[1] for r in rr])
        C = np.array([r[2] for r in rr])
        g = O.reshape(12, 8, len(DISTANCES), -1).mean(1)
        cg = C.reshape(12, 8).mean(1)
        print(
            f"\n{w} noise, past-average CRPS {C.mean():.4f} redrawn days {np.mean([r[5] for r in rr]):.2f}/1000"
        )
        for k, n in enumerate(DISTANCES):
            p = BETA_GRID[g[:, k].argmin(1)]
            ch[w, n] = p
            print(
                f"  {n:5s} CRPS {O[:, k].mean(0).round(4)} picks {sorted(p.tolist())} pooled {BETA_GRID[O[:, k].mean(0).argmin()]} beats past avg {(g[:, k].min(1) < cg).sum()}/12"
            )
        s = np.array(
            [
                slope(
                    np.concatenate([r[3] for r in rr[8 * i : 8 * i + 8]]),
                    np.concatenate([r[4] for r in rr[8 * i : 8 * i + 8]]),
                )
                for i in range(12)
            ]
        )
        p = np.clip(np.round((2 - s) * 2) / 2, -1, 4)
        ch[w, "noise"] = p
        print("  noise rule raw beta", (2 - s).round(2).tolist())
        if w in NOISE_WORLDS:
            rr = [r for r in R if r[0][0] == w and r[0][2]]
            print(
                "  shuffled: best CRPS",
                np.array([r[1] for r in rr]).mean(0).min(1).round(4),
                "past avg",
                round(np.mean([r[2] for r in rr]), 4),
            )
    print()
    for v in ("sym", "asym", "euc"):
        A = np.array([au[w, v] for w in NOISE_WORLDS])
        loss = A.max(1, keepdims=True) - A
        fx = loss.mean(0)
        best = BETA_GRID[A.argmax(1)]
        print(
            v,
            "best beta",
            best,
            "best fixed beta",
            BETA_GRID[fx.argmin()],
            "loss",
            fx.min().round(5),
            "| fixed 0",
            fx[2].round(5),
            "| fixed 2",
            fx[6].round(5),
        )
        for mname in [v, "rev", "noise"] if v == "asym" else [v, "noise"]:
            med = [np.median(ch[w, mname]) for w in NOISE_WORLDS]
            found = sum((abs(m_ - b) <= 0.5 for m_, b in zip(med, best)))
            l = np.mean(
                [loss[i][np.searchsorted(BETA_GRID, ch[w, mname])].mean() for i, w in enumerate(NOISE_WORLDS)]
            )
            print(
                "  method",
                mname,
                "median",
                med,
                "found",
                found,
                "avg loss",
                l.round(5),
                "PASS" if found >= 3 and l < fx.min() else "FAIL",
            )
    print("\nAUC gaps between versions")
    for w in NOISE_WORLDS:
        g = lambda a, b: au[w, a] - au[w, b]
        print(
            w,
            *(
                f"{a}-{b}: at best {g(a, b)[au[w, a].argmax()]:+.4f}, largest {g(a, b)[np.abs(g(a, b)).argmax()]:+.4f} at beta={BETA_GRID[np.abs(g(a, b)).argmax()]}"
                for a, b in (("sym", "euc"), ("asym", "euc"), ("asym", "sym"))
            ),
            sep=" | ",
        )
