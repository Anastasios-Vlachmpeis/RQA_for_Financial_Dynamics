"""Phase A: simulation runs. Results are cached per condition under <out>/phase_a/.
Run: python -m geobench.phase_a <out_dir> shape|level [condition index ...]   (src on the path)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from geobench import arms, readers, rqa, sim, stats

N_DAYS, N_SERIES, TRAIN, INNER, TEST = 3000, 10, range(0, 4), (4,), range(5, 10)
TRAIN_STRIDE, SEEDS, HORIZON = 5, range(3), 5
SHUFFLED = ('Shuffled (control)', 'global')


def series_ends(n):
    return np.arange(arms.W - 1, n - HORIZON)


DESIGNS = {'shape': sim.simulate_shape, 'level': sim.simulate}


def run_condition(ci, out, design='shape'):
    """design 'shape': regimes differ in dynamics only, task A1 (which regime today).
    design 'level': the E3 calm/stressed law, tasks A1 and A2 (A2 onset is unpredictable by construction,
    because regime switches are memoryless)."""
    cond = sim.CONDITIONS[ci]
    path = out / f'{design}_cond{ci}.pkl'
    if path.is_file():
        return pd.read_pickle(path)
    t0 = time.time()
    xs, regs, ends, sid = [], [], [], []
    offset = 0
    for s in range(N_SERIES):
        r, reg = DESIGNS[design](N_DAYS, seed=1000 + s)
        x = sim.daily_rv(sim.observe(r, cond, seed=1000 + s))
        e = series_ends(N_DAYS)
        xs.append(x); regs.append(reg); ends.append(e + offset); sid.append(np.full(len(e), s))
        offset += N_DAYS
    x, reg, end, sid = np.concatenate(xs), np.concatenate(regs), np.concatenate(ends), np.concatenate(sid)
    # windows never cross series: each series has its own offset and ends start at W-1 within it
    nowcast, onset = sim.labels(reg, end, HORIZON)
    pos = np.arange(len(end))
    local = end - np.repeat(np.arange(N_SERIES) * N_DAYS, [np.sum(sid == s) for s in range(N_SERIES)])
    strided = (local % TRAIN_STRIDE) == 0
    fit_all = pos[np.isin(sid, TRAIN) & strided]
    inner_all = pos[np.isin(sid, INNER) & strided]
    test_all = pos[np.isin(sid, TEST)]
    side = readers.har_terms(x, end)

    tasks = {'A1 nowcast': (nowcast, np.ones(len(end), bool))}
    if design == 'level':
        tasks['A2 onset'] = (onset, onset >= 0)
    rows, probs = [], []
    rng = np.random.default_rng(ci)
    plot_cache = {}
    for arm in arms.ARMS + [SHUFFLED]:
        if arm == SHUFFLED:
            base = plot_cache[('Euclidean (log)', 'global')]
            images = base.copy()
            for part in (fit_all, inner_all, test_all):
                images[part] = base[rng.permutation(part)]
        else:
            images = arms.plots(x, end, arm)
        if arm == ('Euclidean (log)', 'global'):
            plot_cache[arm] = images
        feats = rqa.rqa_batch(images.astype(bool))
        for task, (y, valid) in tasks.items():
            fit, inner, test = (p[valid[p]] for p in (fit_all, inner_all, test_all))
            yy = np.where(y >= 0, y, 0).astype(float)
            results = {'RQA + HAR (logistic)': readers.logistic_reader(np.column_stack([side, feats]), yy,
                                                                       np.concatenate([fit, inner]), test)}
            cnn = [readers.cnn_reader(images, side, yy, np.concatenate([fit, inner]), test, seed) for seed in SEEDS]
            results['CNN + HAR'] = np.mean(cnn, axis=0)
            for reader, p in results.items():
                probs.append(pd.DataFrame(dict(condition=cond['name'], task=task, reader=reader,
                                               dissimilarity=arm[0], threshold=arm[1], i=test,
                                               series=sid[test], y=yy[test], p=p)))
            for seed, p in enumerate(cnn):
                rows.append(dict(condition=cond['name'], task=task, reader='CNN + HAR', seed=seed,
                                 dissimilarity=arm[0], threshold=arm[1],
                                 log_loss=stats.log_loss(yy[test], p).mean()))
    for task, (y, valid) in tasks.items():
        fit, inner, test = (p[valid[p]] for p in (fit_all, inner_all, test_all))
        yy = np.where(y >= 0, y, 0).astype(float)
        p = readers.logistic_reader(side, yy, np.concatenate([fit, inner]), test)
        probs.append(pd.DataFrame(dict(condition=cond['name'], task=task, reader='HAR only (logistic)',
                                       dissimilarity='none', threshold='none', i=test, series=sid[test],
                                       y=yy[test], p=p)))
    result = dict(probs=pd.concat(probs, ignore_index=True), seeds=pd.DataFrame(rows))
    pd.to_pickle(result, path)
    print(f"{design} {cond['name']}: {time.time() - t0:.0f} s", flush=True)
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    out = Path(sys.argv[1]) / 'phase_a'
    out.mkdir(parents=True, exist_ok=True)
    design = sys.argv[2]
    which = [int(c) for c in sys.argv[3:]] or range(len(sim.CONDITIONS))
    for ci in which:
        run_condition(ci, out, design)
