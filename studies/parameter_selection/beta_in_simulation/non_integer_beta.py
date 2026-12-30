"""Non-integer beta, in steps of 0.1.

Gamma-shaped noise with variance phi * level**(2 - beta) for beta = -0.6, 0, 0.3, 0.7, 1, 1.4 and 2."""

import pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulation import (
    EMBEDDING_M,
    OUT,
    PAIR_I,
    PAIR_J,
    WINDOW_DAYS,
    auc,
    beta_divergence,
    hidden_states,
    level_value,
    pair_distances,
)
import noise_rule

NOISE_BETAS = [-0.6, 0, 0.3, 0.7, 1, 1.4, 2]
BETA_GRID = np.round(np.arange(-1.5, 3.01, 0.1), 1)


def gamma_noise(rng, b, mu, phi):
    """Gamma-shaped noise with the wanted growth in variance."""
    return np.maximum(rng.gamma(mu**b / phi, phi * mu ** (1 - b)), 1e-09)


def truth(s):
    """Pairs of states whose four hidden levels all match."""
    eq = s[:, :, None] == s[:, None, :]
    t = np.ones((len(s), len(PAIR_I)), bool)
    for k in range(EMBEDDING_M):
        t &= eq[:, PAIR_I + k, PAIR_J + k]
    return t


def auc_curves(rng, b, phi, n, grid, asym=True):
    """AUC per window for each beta, symmetric and asymmetric."""
    s = hidden_states(rng, n, WINDOW_DAYS, 17, "three")
    x = gamma_noise(rng, b, level_value(s, 17), phi)
    t = truth(s)
    ok = (t.sum(1) >= 5) & ((~t).sum(1) >= 5)
    x, t = (x[ok], t[ok])
    X, Y = (x[:, :, None], x[:, None, :])
    o = []
    for g in grid:
        g = float(g)
        u, l = pair_distances(beta_divergence(X, Y, 0 if abs(g) < 1e-09 else 1 if abs(g - 1) < 1e-09 else g))
        o.append((auc((u + l) / 2, t), auc(np.hstack([u, l]), np.hstack([t, t])) if asym else 0 * u[:, 0]))
    return np.transpose(np.array(o), (1, 2, 0))


def noise_strength_for(b):
    """Noise strength that gives AUC 0.8 at the matching beta."""
    lo, hi = (0.0001, 3.0)
    for _ in range(11):
        m = np.sqrt(lo * hi)
        q = auc_curves(np.random.default_rng([30, NOISE_BETAS.index(b)]), b, m, 300, [b], False)[0].mean()
        lo, hi = (m, hi) if q > 0.8 else (lo, m)
    return m


def auc_batch(a):
    i, k, phi = a
    return (i, auc_curves(np.random.default_rng([31, i, k]), NOISE_BETAS[i], phi, 125, BETA_GRID))


def noise_rule_batch(a):
    i, dy, g, phi = a
    rng = np.random.default_rng([32, i, int(100 * (dy or 0)), g])
    if dy is None:
        mu = level_value(np.stack([hidden_states(rng, 1, 1000, 17, "three")[0] for _ in range(8)]), 17)
    else:
        z = noise_rule.drifting_series(rng, 8, dy, 0.25)
        mu = 10 ** np.abs((z + 1.5) % 2 - 1)
    x = gamma_noise(rng, NOISE_BETAS[i], mu, phi)
    e, se, _, _ = noise_rule.estimate_beta(x, B=100)
    return (i, dy, e, se, noise_rule.carry_over(x))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        phi = list(ex.map(noise_strength_for, NOISE_BETAS))
        print("phi", dict(zip(NOISE_BETAS, np.round(phi, 4))), flush=True)
        runs = list(
            ex.map(
                noise_rule_batch,
                [(i, dy, g, phi[i]) for i in range(7) for dy in (None, 0.98, 0.95) for g in range(24)],
                chunksize=4,
            )
        )
        for dy in (None, 0.98, 0.95):
            print("\nnoise rule", dy or "stepped")
            for i, b in enumerate(NOISE_BETAS):
                r = np.array([n[2:] for n in runs if n[0] == i and n[1] == dy])
                print(
                    b,
                    f"median {np.median(r[:, 0]):.3f} spread {r[:, 0].std():.3f} se {np.median(r[:, 1]):.3f} cover {(abs(r[:, 0] - b) < 1.96 * r[:, 1]).mean():.2f} declined {((r[:, 2] < 0.85) | (r[:, 1] > 0.5)).sum()}/24",
                )
        A = list(ex.map(auc_batch, [(i, k, phi[i]) for i in range(7) for k in range(16)]))
        pickle.dump((NOISE_BETAS, BETA_GRID, A, runs), open(OUT / "non_integer_beta.pkl", "wb"))
        rng = np.random.default_rng(33)
        for v, n in ((0, "symmetric"), (1, "asymmetric")):
            print("\n" + n)
            for i, b in enumerate(NOISE_BETAS):
                c = np.vstack([a[v] for k, a in A if k == i])
                m = c.mean(0)
                j = m.argmax()
                bs = [BETA_GRID[c[rng.integers(0, len(c), len(c))].mean(0).argmax()] for _ in range(500)]
                near = BETA_GRID[m >= m[j] - 0.001]
                need = []
                for q in (1, 3, 5):
                    z = c[:, j] - c[:, j + q]
                    need.append(int(np.ceil((2 * z.std() / max(z.mean(), 1e-09)) ** 2)))
                print(
                    b,
                    f"best {BETA_GRID[j]} CI {np.quantile(bs, [0.025, 0.975])} AUC {m[j]:.4f} within .001: {near.min()}..{near.max()} loss at matching {m[j] - m[np.abs(BETA_GRID - b).argmin()]:.5f} loss .1/.2/.3/.5 {[round(float(max(m[j] - m[j + q], m[j] - m[j - q])), 5) for q in (1, 2, 3, 5)]} windows {need}",
                )
