"""Follow-up, added after the main run: every input picked the largest simulation setting, so this tries longer training
and a larger learning rate on clean data. Only the held-out training series are scored, never the test series.
Run: python -m rawseries.longer <repo_root>"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from geobench import stats
from rawseries import run, spec

EPOCHS, RATES = (10, 20, 40, 80), (0.003, 0.01)


def job(args):
    import torch
    torch.set_num_threads(1)
    from rawseries.nets import fit_predict
    name, lr, k = args
    d = run.sim_data(0)
    train, held = d['splits'][k]
    x = spec.scale(spec.window_input(d['x'], d['ends'], name), train)
    out = fit_predict(x, d['side'], d['y'], train, held, spec.TUNE_SEED, lr, EPOCHS)
    har = stats.log_loss(d['y'][held], run.readers.logistic_reader(d['side'], d['y'], train, held)).mean()
    return [dict(input=name, lr=lr, split=k, epochs=e, har=har,
                 log_loss=stats.log_loss(d['y'][held], p).mean()) for e, p in out.items()]


if __name__ == '__main__':
    todo = [(n, lr, k) for n in (*spec.PLOTS, *spec.SERIES) for lr in RATES for k in range(5)]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for rs in pool.map(job, todo) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(Path(sys.argv[1]) / 'Research/tables/rawseries/sim_longer_training.csv.gz', index=False, float_format='%.7g')
    m = df.groupby(['input', 'lr', 'epochs'])[['log_loss', 'har']].mean()
    print((m.log_loss / m.har).unstack(['lr', 'epochs']).round(3).to_string())
