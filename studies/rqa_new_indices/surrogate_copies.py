"""Real windows against copies of themselves: 20 shuffled copies (same values, no order) and 20 IAAFT copies (same values,
same linear autocorrelation). 200 windows per index, spread evenly over the years.

    python surrogate_copies.py"""
import pickle

import numpy as np

import compute_measures as cm
import market_windows as mw
import threshold_rules as tr
from rqadesc import surrogates

COPIES, WINDOWS = 20, 200
BETAS = tr.FEW_BETAS


def _copies(args):
    i, v = args
    return np.array([v] + [surrogates.shuffle(v, [i, c, 1]) for c in range(COPIES)]
                    + [surrogates.iaaft(v, [i, c, 2])[0] for c in range(COPIES)])


def main():
    out = mw.OUT / 'surrogate_copies'
    out.mkdir(parents=True, exist_ok=True)
    cm.warm_up()
    keep = [0, 1] + [2 + list(tr.BETAS).index(b) for b in BETAS]
    with cm.pool() as ex:
        for s in mw.SYMBOLS:
            saved = pickle.load(open(mw.OUT / 'measures' / f'{s[1:]}.pkl', 'rb'))          # same fixed radius as the real run
            rv, _ = mw.load_market(s)
            meta = saved['meta'].iloc[np.linspace(0, len(saved['meta']) - 1, WINDOWS).round().astype(int)].reset_index(drop=True)
            win = mw.windows_of(rv / np.nanmedian(rv), meta.end)
            win = np.concatenate(list(ex.map(_copies, enumerate(win), chunksize=10)))
            v = cm.measure(ex, win, saved['radius'][:, keep], saved['full'], saved['full_beta'][:, keep], BETAS)
            v = v.reshape(WINDOWS, 1 + 2 * COPIES, *v.shape[1:])
            z = {}
            for kind, c in (('shuffled', v[:, 1:1 + COPIES]), ('IAAFT', v[:, 1 + COPIES:])):
                sd = c.std(1)
                z[kind] = (v[:, 0] - c.mean(1)) / np.where(sd > 1e-9, sd, np.nan)
            pickle.dump(dict(meta=meta, z=z), open(out / f'{s[1:]}.pkl', 'wb'))
            print(s, 'done', flush=True)


if __name__ == '__main__':
    main()
