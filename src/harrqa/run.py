"""Forecasts and daily losses for every model. Run (src on the path):
    python -m harrqa.run <data_dir> <out_dir> dev|holdout [spec.json] [--baselines-only]
data_dir holds train.csv and panel_2003_2019.csv. Without a spec (or with --baselines-only) only the baselines
and baseline + window statistics are run, so no RQA pair is fitted before the freeze."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from harrqa import data, features as fe, models

BASELINES = ('HAR', 'HAR-CJ', 'SHAR')
CAL_LAST_YEAR = {'dev': 2008, 'holdout': 2014}     # fixed-radius ε is calibrated on windows ending by then


def model_list(pairs):
    """(name, baseline, kind, pair) for every model; kind says which regressors are added."""
    out = []
    for b in BASELINES:
        out += [(b, b, 'baseline', ''), (f'{b} + stats', b, 'stats', '')]
        for p in pairs:
            n = p['name']
            out += [(f'{b} + {n}', b, 'pair', n), (f'{b} + {n} (time-shuffled)', b, 'time-shuffled', n),
                    (f'{b} + {n} (window-shuffled)', b, 'window-shuffled', n),
                    (f'{b} + stats + {n}', b, 'stats + pair', n)]
    return out


def setting_key(p):
    return (p['diss'], p['rule'], int(p['k']))


def pair_features(mkt, win, pairs, mode, seed):
    """Per pair: the two measures, the same from within-window shuffled plots, and a time-permuted copy."""
    years = mkt['dates'].year
    cal = years <= CAL_LAST_YEAR[mode]
    shuffled_win = fe.shuffle_within(win, seed)
    cache, out = {}, {}
    rng = np.random.default_rng(seed + 1000)
    for p in pairs:
        key = setting_key(p)
        if key not in cache:
            setting = dict(diss=key[0], rule=key[1], k=key[2])
            eps = fe.calibrate_eps(win[cal], key[0], key[2]) if key[1] == 'fixed radius' else None
            cache[key] = (fe.rqa_features(win, setting, eps), fe.rqa_features(shuffled_win, setting, eps))
        cols = [fe.RQA_NAMES.index(m) for m in p['measures']]
        real, wshuf = cache[key][0][:, cols], cache[key][1][:, cols]
        tshuf = real.copy()
        for part in (np.flatnonzero(years <= 2014), np.flatnonzero(years > 2014)):   # permute within each period
            tshuf[part] = real[rng.permutation(part)]
        out[p['name']] = {'pair': real, 'window-shuffled': wshuf, 'time-shuffled': tshuf}
    return out


def run_market(symbol, panel, mode, pairs):
    mkt = data.market(panel.loc[symbol])
    win = fe.windows(mkt)
    base = fe.baselines(mkt)
    st = fe.window_stats(win)
    pf = pair_features(mkt, win, pairs, mode, seed=data.SYMBOLS.index(symbol)) if pairs else {}
    frames = []
    for h in data.HORIZONS:
        y = mkt['targets'][h]
        blocks = data.schedule(mkt, mode, h)
        for name, b, kind, pn in model_list(pairs):
            extra = {'baseline': None, 'stats': st}.get(kind)
            if kind in ('pair', 'time-shuffled', 'window-shuffled'):
                extra = pf[pn][kind]
            elif kind == 'stats + pair':
                extra = np.column_stack([st, pf[pn]['pair']])
            idx, f = models.forecast(base[b], extra, y, blocks)
            frames.append(pd.DataFrame(dict(symbol=symbol, h=h, model=name, baseline=b, kind=kind, pair=pn,
                                            i=idx, date=mkt['dates'][idx], y=y[idx], f=f, **models.losses(y[idx], f))))
    return pd.concat(frames, ignore_index=True)


def main(argv):
    data_dir, out, mode = Path(argv[0]), Path(argv[1]), argv[2]
    rest = [a for a in argv[3:] if not a.startswith('--')]
    pairs = [] if '--baselines-only' in argv or not rest else json.loads(Path(rest[0]).read_text('utf-8'))['pairs']
    tag = f'{mode}_baselines' if not pairs else mode
    if pairs:                                   # RQA pairs are only fitted under a frozen spec
        from harrqa import freeze
        freeze.verify(out / 'frozen_spec.json', pairs)
    out.mkdir(parents=True, exist_ok=True)
    panel = data.load(data_dir, mode)
    res = []
    for s in data.SYMBOLS:
        t0 = time.time()
        res.append(run_market(s, panel, mode, pairs))
        print(f'{s} {tag}: {time.time() - t0:.0f} s', flush=True)
    daily = pd.concat(res, ignore_index=True)
    path = out / f'daily_{tag}.pkl.gz'
    daily.to_pickle(path)
    print(path)


if __name__ == '__main__':
    main(sys.argv[1:])
