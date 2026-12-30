"""Checks that the comparison is like for like. Run: python -m rawseries.check <repo_root>"""
import sys
from pathlib import Path

import numpy as np

from geobench import arms, readers
from rawseries import run, spec
from rawseries.nets import PlotCNN, SeriesCNN, fit_predict


def main(root):
    size = lambda net: sum(p.numel() for p in net.parameters())
    print('weights, plot CNN and series CNN:', size(PlotCNN()), size(SeriesCNN()))
    d = run.real_data(root, '.AEX')
    print('last day used:', d['dates'].max().date())
    states = arms.embed_windows(d['rv'], d['ends'][:200])
    scale = np.exp(np.log(states).mean((1, 2)))[:, None, None]
    for beta in (1, 5):
        D = spec.beta_matrix(states, beta) * scale ** beta
        average = (D + np.swapaxes(D, 1, 2)) / 2
        same = np.allclose(average / scale ** beta, arms.dissimilarity(states, f'β = {beta}') / scale ** beta)
        R = spec.beta_plots(d['rv'], d['ends'], beta)
        lone = ((R != np.swapaxes(R, 1, 2)) & (R == 1)).sum() / R.sum()
        rate = R.sum() / (len(R) * arms.N_STATES * (arms.N_STATES - 1))
        print(f'β = {beta}: averaging both directions gives the old matrix: {same}; recurrence rate {rate:.3f}; '
              f'points without a mirror image {lone:.0%}')
    fold, fit, score_all = d['folds'][0]
    task, y, train, score = next(run.tasks(d, fit, score_all))
    plots = spec.window_input(d['rv'], d['ends'], 'Euclidean (log)')
    new = fit_predict(plots, d['side'], y, train, score, 0, 0.001, (5, 10))[10]
    old = readers.cnn_reader(plots, d['side'], y, train, score, 0)
    print('plot CNN at the default setting against the benchmark code, largest difference in probability:', np.abs(new - old).max())
    series = spec.window_input(d['rv'], d['ends'], 'Series (log)')
    print('series window ends today:', np.allclose(np.exp(series[:, -1]), d['rv'][d['ends']]))
    har = readers.logistic_reader(d['side'], y, train, score)
    for name, x in (('plot', plots), ('series', spec.scale(series, train))):
        p = fit_predict(x, d['side'], y, train, score, 0, 0.0, (1,))[1]
        print(f'untrained {name} CNN equals HAR:', np.allclose(p, har, atol=1e-6))
    for tr, held in spec.time_blocks(d['ends'], train):
        gap = np.abs(d['ends'][tr][:, None] - d['ends'][held][None]).min()
        print(f'tuning split: {len(tr)} train, {len(held)} held out, {int(y[held].sum())} events, closest gap {gap} sessions')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
