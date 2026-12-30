"""Added after seeing non_integer_beta: is the best beta closer to the matching beta when there is less noise?"""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from non_integer_beta import NOISE_BETAS, BETA_GRID, auc_curves

NOISE_STRENGTH = {-0.6: 0.0169, 2: 0.3604, 0: 0.0359}


def auc_batch(a):
    b, f, k = a
    return (
        b,
        f,
        auc_curves(
            np.random.default_rng([34, NOISE_BETAS.index(b), f, k]), b, NOISE_STRENGTH[b] / f, 125, BETA_GRID
        ),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(auc_batch, [(b, f, k) for b in NOISE_STRENGTH for f in (4, 16) for k in range(8)]))
    for b in NOISE_STRENGTH:
        for f in (4, 16):
            c = [np.vstack([r[2][v] for r in R if r[:2] == (b, f)]).mean(0) for v in (0, 1)]
            print(
                b,
                "noise variance /",
                f,
                "best sym",
                BETA_GRID[c[0].argmax()],
                "asym",
                BETA_GRID[c[1].argmax()],
                "AUC",
                c[0].max().round(3),
            )
