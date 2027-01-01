"""Freeze the protocol and the pair list before development is run with RQA, and check it before the holdout.
    python -m harrqa.freeze <pairs.json> <out_dir>      writes <out_dir>/frozen_spec.json (never overwrites)
The holdout run calls verify(), which refuses to run if the code or the pairs changed since the freeze."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from harrqa import data, run, stats, summarise

HERE = Path(__file__).parent
MODULES = ['data.py', 'features.py', 'models.py', 'stats.py', 'run.py', 'summarise.py']
DEPS = {'geobench/rqa.py': HERE.parent / 'geobench/rqa.py', 'geobench/stats.py': HERE.parent / 'geobench/stats.py',
        'rqadesc/geometry.py': HERE.parent / 'rqadesc/geometry.py'}


def hashes():
    files = {m: HERE / m for m in MODULES} | DEPS
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()}


def spec(pairs):
    return {
        'frozen_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'pairs': pairs,
        'plots': {'m': 4, 'tau': 1, 'window': data.W, 'states': data.W - 3, 'lmin': 2,
                  'fixed threshold eps': f'pooled quantile of windows ending by {run.CAL_LAST_YEAR}'},
        'baselines': list(run.BASELINES),
        'models': 'baseline; baseline + stats (sd, max-median and lag-1 autocorrelation of log rv5 in the window); baseline + pair; '
                  'baseline + pair time-shuffled; baseline + pair from within-window shuffled plots; baseline + stats + pair',
        'fit': f'OLS on log target, expanding window from 2003, refit every {data.REFIT_EVERY} origins, '
               'level forecast exp(fit + s2/2)',
        'targets': {f'h={h}': f'mean rv5 over the next {h} sessions' for h in data.HORIZONS},
        'scoring': {'development': f'{data.DEV_SCORE[0]}-{data.DEV_SCORE[1]} (train.csv only)',
                    'holdout': f'{data.HOLDOUT_SCORE[0]}-{data.HOLDOUT_SCORE[1]}, scored once'},
        'losses': list(summarise.LOSSES), 'primary': 'QLIKE, h=1',
        'tests': {'paired': f'Diebold-Mariano, Newey-West (5 lags at h=1, 2h at h>1), HLN correction, t(n-1); '
                            f'Holm per market, horizon, loss and comparison type; alpha {summarise.ALPHA}',
                  'adds': f'95% bootstrap CI over markets of the mean relative loss difference below zero, Holm-better '
                          f'in >= {summarise.MIN_BETTER} of 8 markets and worse in none',
                  'survives controls': 'pooled CI below zero against each of: time-shuffled pair, window-shuffled pair, '
                                       'and (baseline + stats + pair vs baseline + stats)',
                  'mcs': f'Hansen-Lunde-Nason T_max, {summarise.MCS_ALPHA:.0%}, moving-block bootstrap (block 10, 2000 draws), '
                         'per market, horizon and loss, all models'},
        'code_sha256': hashes(),
    }


def verify(spec_path, pairs):
    s = json.loads(Path(spec_path).read_text('utf-8'))
    if s['code_sha256'] != hashes():
        sys.exit('code changed since the freeze')
    if s['pairs'] != pairs:
        sys.exit('pair list differs from the frozen one')
    return s


if __name__ == '__main__':
    pairs = json.loads(Path(sys.argv[1]).read_text('utf-8'))['pairs']
    path = Path(sys.argv[2]) / 'frozen_spec.json'
    if path.exists():
        sys.exit(f'{path} exists: the protocol is already frozen')
    path.write_text(json.dumps(spec(pairs), indent=2, ensure_ascii=False), encoding='utf-8')
    print(path)
