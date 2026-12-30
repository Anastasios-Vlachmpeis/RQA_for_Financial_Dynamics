"""All runs. Results are cached per simulation setting or per index and are skipped if already there.
Run: python -m rawseries.run <repo_root> sim|real   (src on the path, torch installed; WORKERS=4 by default)."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from geobench import phase_a, phase_b, readers, sim, stats
from rawseries import spec


def tune(inputs, side, y, splits):
    """Held-out log-loss of every setting, one row per split and setting. Splits whose training days hold no event are skipped."""
    from rawseries.nets import fit_predict
    rows = []
    for k, (train, held) in enumerate(splits):
        if len(np.unique(y[train])) < 2:          # no event to learn from; the same splits drop out for every input
            continue
        x = spec.scale(inputs, train)
        for lr in spec.LEARNING_RATES:
            for ep, p in fit_predict(x, side, y, train, held, spec.TUNE_SEED, lr, spec.EPOCHS).items():
                rows.append(dict(split=k, lr=lr, epochs=ep, days=len(held), log_loss=stats.log_loss(y[held], p).mean()))
    return pd.DataFrame(rows)


def final(inputs, side, y, train, score, lr, epochs):
    """Five seeds at one setting, trained on all training days. Returns the mean probability and each seed's loss."""
    from rawseries.nets import fit_predict
    x = spec.scale(inputs, train)
    ps = [fit_predict(x, side, y, train, score, s, lr, (epochs,))[epochs] for s in spec.SEEDS]
    return np.mean(ps, axis=0), [stats.log_loss(y[score], p).mean() for p in ps]


def pick(tuning, by):
    """The setting with the lowest average held-out loss, for each group in `by`."""
    m = tuning.groupby([*by, 'lr', 'epochs']).log_loss.mean().reset_index()
    return m.loc[m.groupby(by).log_loss.idxmin()].set_index(by)


# ---------------------------------------------------------------- simulation
def sim_data(ci):
    """The same ten simulated series, training days and test days as the geometry benchmark (phase_a, 'shape')."""
    n = phase_a.N_DAYS
    xs, regs, ends, sid = [], [], [], []
    for s in range(phase_a.N_SERIES):
        r, reg = sim.simulate_shape(n, seed=1000 + s)
        xs.append(sim.daily_rv(sim.observe(r, sim.CONDITIONS[ci], seed=1000 + s)))
        e = phase_a.series_ends(n)
        regs.append(reg); ends.append(e + s * n); sid.append(np.full(len(e), s))
    x, reg, ends, sid = map(np.concatenate, (xs, regs, ends, sid))
    strided = (ends % n) % phase_a.TRAIN_STRIDE == 0
    train_series = [*phase_a.TRAIN, *phase_a.INNER]
    train = np.flatnonzero(np.isin(sid, train_series) & strided)
    test = np.flatnonzero(np.isin(sid, list(phase_a.TEST)))
    splits = [(train[sid[train] != s], train[sid[train] == s]) for s in train_series]
    return dict(x=x, ends=ends, sid=sid, y=reg[ends].astype(float), side=readers.har_terms(x, ends),
                train=train, test=test, splits=splits)


def sim_job(args):
    """One simulation setting and one input: tune, then train with the chosen setting and score the test series."""
    import torch
    torch.set_num_threads(1)
    ci, name, out = args
    path = out / f"sim{ci}_{name.replace(' ', '')}.pkl"
    if path.is_file():
        return
    t0, d = time.time(), sim_data(ci)
    cond = sim.CONDITIONS[ci]['name']
    inputs = spec.window_input(d['x'], d['ends'], name)
    tuning = tune(inputs, d['side'], d['y'], d['splits']).assign(condition=cond, input=name)
    best = pick(tuning, ['condition', 'input']).iloc[0]
    chosen = (float(best.lr), int(best.epochs))
    runs = [(name, 'tuned', chosen, inputs)]
    if name in spec.NEW_INPUTS:
        runs.append((name, 'default', spec.DEFAULT, inputs))
    runs += [(control, 'tuned', chosen, spec.shuffled(inputs, (d['train'], d['test']), ci))
             for control, source in spec.SHUFFLED.items() if source == name]
    probs, seeds = [], []
    for label, setting, (lr, ep), z in runs:
        p, losses = final(z, d['side'], d['y'], d['train'], d['test'], lr, ep)
        key = dict(condition=cond, input=label, setting=setting)
        probs.append(pd.DataFrame(key | dict(series=d['sid'][d['test']], i=d['test'], y=d['y'][d['test']], p=p)))
        seeds += [key | dict(seed=s, log_loss=v) for s, v in enumerate(losses)]
    if name == spec.INPUTS[0]:
        p = readers.logistic_reader(d['side'], d['y'], d['train'], d['test'])
        probs.append(pd.DataFrame(dict(condition=cond, input='HAR only', setting='tuned', series=d['sid'][d['test']],
                                       i=d['test'], y=d['y'][d['test']], p=p)))
    pd.to_pickle(dict(probs=pd.concat(probs), seeds=pd.DataFrame(seeds), tuning=tuning), path)
    print(f'{cond} | {name}: {time.time() - t0:.0f} s', flush=True)


# ---------------------------------------------------------------- real data
def real_data(root, symbol):
    """2003-2014 only (phase_b.load reads train.csv for these years), same days, labels and folds as phase B."""
    panel = phase_b.load(root, (2003, 2014))
    rv, bv, ends, dates = phase_b.market_samples(panel.loc[symbol])
    return dict(rv=rv, bv=bv, ends=ends, dates=dates, side=readers.har_terms(rv, ends),
                folds=phase_b.splits(dates, ends, 'dev'))


def tasks(d, fit, score):
    """(task, 0/1 labels, training days, scored days) for one fold."""
    for task, y in phase_b.make_labels(d['rv'], d['bv'], d['ends'], fit).items():
        ok = y >= 0
        yield task, np.where(ok, y, 0).astype(float), fit[ok[fit]], score[ok[score]]


def real_tune_job(args):
    import torch
    torch.set_num_threads(1)
    root, symbol, name, out = args
    path = out / f"tune_{symbol.strip('.')}_{name.replace(' ', '')}.pkl"
    if path.is_file():
        return
    t0, d = time.time(), real_data(root, symbol)
    inputs = spec.window_input(d['rv'], d['ends'], name)
    rows = [tune(inputs, d['side'], y, spec.time_blocks(d['ends'], train)).assign(symbol=symbol, input=name, fold=fold, task=task)
            for fold, fit, score in d['folds'] for task, y, train, _ in tasks(d, fit, score)]
    pd.to_pickle(pd.concat(rows), path)
    print(f'tune {symbol} | {name}: {time.time() - t0:.0f} s', flush=True)


def real_final_job(args):
    import torch
    torch.set_num_threads(1)
    root, symbol, name, chosen, out = args
    path = out / f"final_{symbol.strip('.')}_{name.replace(' ', '')}.pkl"
    if path.is_file():
        return
    t0, d = time.time(), real_data(root, symbol)
    inputs = spec.window_input(d['rv'], d['ends'], name)
    probs, seeds = [], []
    for fold, fit, score_all in d['folds']:
        for task, y, train, score in tasks(d, fit, score_all):
            best = chosen.loc[(name, fold, task)]
            setting = (float(best.lr), int(best.epochs))
            runs = [(name, 'tuned', setting, inputs)]
            if name in spec.NEW_INPUTS:
                runs.append((name, 'default', spec.DEFAULT, inputs))
            runs += [(control, 'tuned', setting, spec.shuffled(inputs, (train, score), int(fold)))
                     for control, source in spec.SHUFFLED.items() if source == name]
            key = dict(symbol=symbol, fold=fold, task=task)
            for label, kind, (lr, ep), z in runs:
                p, losses = final(z, d['side'], y, train, score, lr, ep)
                probs.append(pd.DataFrame(key | dict(input=label, setting=kind, i=score, y=y[score], p=p)))
                seeds += [key | dict(input=label, setting=kind, seed=s, log_loss=v) for s, v in enumerate(losses)]
            if name == spec.INPUTS[0]:
                p = readers.logistic_reader(d['side'], y, train, score)
                probs.append(pd.DataFrame(key | dict(input='HAR only', setting='tuned', i=score, y=y[score], p=p)))
    pd.to_pickle(dict(probs=pd.concat(probs), seeds=pd.DataFrame(seeds)), path)
    print(f'final {symbol} | {name}: {time.time() - t0:.0f} s', flush=True)


def collect(paths, out, stem):
    """Join the per-job caches into the small files that the notebook reads."""
    parts = [pd.read_pickle(p) for p in paths]
    for key in parts[0]:
        df = pd.concat([q[key] for q in parts], ignore_index=True)
        if 'p' in df:
            df['p'] = df.p.astype('float32')
            df['y'] = df.y.astype('int8')
        df.to_csv(out / f'{stem}_{key}.csv.gz', index=False, float_format='%.7g')


def main(root, which):
    out = root / 'Research/tables/rawseries'
    jobs = out / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    slug = lambda n: n.replace(' ', '')
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 4))) as pool:
        # plots first: they take longest, so the short series jobs fill the gaps at the end
        order = [*spec.PLOTS, *spec.SERIES]
        if which == 'sim':
            n = range(len(sim.CONDITIONS))
            list(pool.map(sim_job, [(ci, name, jobs) for name in order for ci in n]))
            collect([jobs / f'sim{ci}_{slug(name)}.pkl' for ci in n for name in spec.INPUTS], out, 'sim')
        else:
            pairs = [(s, name) for name in order for s in spec.MARKETS]
            list(pool.map(real_tune_job, [(root, s, name, jobs) for s, name in pairs]))
            tuning = pd.concat([pd.read_pickle(jobs / f"tune_{s.strip('.')}_{slug(name)}.pkl") for s, name in pairs],
                               ignore_index=True)
            tuning.to_csv(out / 'real_tuning.csv.gz', index=False, float_format='%.7g')
            chosen = pick(tuning, ['input', 'fold', 'task'])          # one setting shared by all indices
            list(pool.map(real_final_job, [(root, s, name, chosen, jobs) for s, name in pairs]))
            collect([jobs / f"final_{s.strip('.')}_{slug(name)}.pkl" for s, name in pairs], out, 'real')


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
