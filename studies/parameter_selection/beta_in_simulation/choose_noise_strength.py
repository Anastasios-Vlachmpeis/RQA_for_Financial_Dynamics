"""Choose the noise strength so that the best AUC is close to 0.8.

Prints best AUCs only, never which beta won. small_volatility_moves.json is its choice. large_volatility_moves.json is the
runner-up, used after the first design moved volatility too little for beta to matter."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulation import (
    NOISE_SEED,
    NOISE_WORLDS,
    OUT,
    WINDOW_DAYS,
    add_noise,
    hidden_states,
    level_value,
    noisy_windows,
    score_every_beta,
)
from itertools import product


def noise_strength_for(a):
    w, L, mv = a
    best = None
    lo, hi = (0.0001, 3.0 if w in ("inverse_gaussian", "gamma") else 1.0)

    def ev(phi):
        rng = np.random.default_rng([1, NOISE_SEED[w], L, len(mv)])
        s, x, r = noisy_windows(rng, w, 200, L, mv, phi)
        c = score_every_beta(s, x, full=False)
        return max(c["sym"].mean(0).max(), c["asym"].mean(0).max())

    def bad(phi):
        rng = np.random.default_rng([1, 9, NOISE_SEED[w], L, len(mv)])
        return (
            (add_noise(rng, w, level_value(hidden_states(rng, 20000, WINDOW_DAYS, L, mv), L), phi) <= 0)
            .any(1)
            .mean()
        )

    if w in ("poisson", "gaussian"):
        a_, b_ = (0.0001, 1.0)
        for _ in range(14):
            m_ = np.sqrt(a_ * b_)
            a_, b_ = (m_, b_) if bad(m_) <= 0.01 else (a_, m_)
        hi = a_
    q = ev(hi)
    if q < 0.8:
        for _ in range(9):
            m_ = np.sqrt(lo * hi)
            q = ev(m_)
            lo, hi = (m_, hi) if q > 0.8 else (lo, m_)
        hi = m_
    return (w, L, mv, float(hi), float(q))


if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(4) as e:
        R = list(e.map(noise_strength_for, product(NOISE_WORLDS, (5, 9, 17), ("one", "three", "any"))))
    g = {}
    for w, L, mv, p, q in R:
        g.setdefault((L, mv), {})[w] = (p, q)
    for k, v in g.items():
        print(
            k,
            {w: (round(p, 4), round(q, 3)) for w, (p, q) in v.items()},
            "gap",
            round(np.mean([abs(q - 0.8) for _, q in v.values()]), 4),
        )
    k = min(g, key=lambda k: np.mean([abs(q - 0.8) for _, q in g[k].values()]))
    json.dump(
        dict(
            L=k[0],
            mv=k[1],
            phi={w: p for w, (p, q) in g[k].items()},
            auc={w: q for w, (p, q) in g[k].items()},
        ),
        open(OUT / "chosen_noise_strength.json", "w"),
        indent=1,
    )
    print("chosen", k, time.time() - t)
