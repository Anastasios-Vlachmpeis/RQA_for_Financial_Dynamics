"""The same measures with other settings: one or two days per state instead of four, and windows of 32 or 126 days.
Every third window.

    python other_windows_and_embeddings.py"""
import pickle

import numpy as np

import compute_measures as cm
import market_windows as mw
import threshold_rules as tr

BETAS = tr.FEW_BETAS
SETTINGS = {'1 day per state': dict(m=1, w=63), '2 days per state': dict(m=2, w=63),
            '32-day windows': dict(m=4, w=32), '126-day windows': dict(m=4, w=126)}


def main():
    out = mw.OUT / 'other_settings'
    out.mkdir(parents=True, exist_ok=True)
    cm.warm_up()
    with cm.pool() as ex:
        for name, c in SETTINGS.items():
            data = {}
            for s in mw.SYMBOLS:
                rv, meta = mw.load_market(s, c['w'])
                meta = meta.iloc[::3].reset_index(drop=True)
                win = mw.windows_of(rv / np.nanmedian(rv), meta.end, c['w'])
                data[s] = win, meta, cm.chosen(ex, win, BETAS, c['m'])
            full, full_beta = cm.mean_rates(np.concatenate([d[2] for d in data.values()]))
            values = {s: cm.measure(ex, win, cm.calibrate(win, full, BETAS, c['m']), full, full_beta, BETAS, c['m'])
                      for s, (win, _, _) in data.items()}
            pickle.dump(dict(full=full, meta={s: d[1] for s, d in data.items()}, chosen={s: d[2] for s, d in data.items()},
                             values=values), open(out / f'{name}.pkl', 'wb'))
            print(f'{name}: average chosen recurrence rate {full:.3f}', flush=True)


if __name__ == '__main__':
    main()
