"""Approaches 2 and 3: a small CNN that looks at the plot of the last 32 days, with HAR and without it.

    python cnn_on_plots.py

with HAR:    the CNN forecasts HAR's error (log rv5 minus the HAR forecast).
without HAR: the CNN forecasts the level of rv5 from the plot alone.
Network, learning rate, 20 passes and batch size are those of studies/har_plus_rqa_forecast/har_plus_plot_images.ipynb
and studies/parameter_selection/beta_grid_search.ipynb. Five seeds. Each index is saved when it is done."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import forecast_setup as fs
from har_plus_rqa_measures import distance, recurrences

DAYS, M, SEEDS = 32, 4, range(5)
PLOTS = [('Euclidean (raw) = β 2', 'no β', 'Euclidean (raw)'), ('Euclidean (log)', 'no β', 'Euclidean (log)'),
         *((f'β = {b}', v, f'β = {b}') for v in ('averaged', 'two-direction') for b in (0, 1, 4, 6))]
SHUFFLED = [('Euclidean (log)', 'no β'), ('β = 1', 'averaged'), ('β = 1', 'two-direction')]


def images(m, plot, version):
    win = fs.last_days(m, DAYS)
    s = np.lib.stride_tricks.sliding_window_view(win / np.median(win, 1, keepdims=True), M, axis=1)
    return torch.from_numpy(recurrences(distance(s, plot, version), 'rate')[:, None]).float()


def network(positive):
    layers = [nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3), nn.ReLU(),
              nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(64, 1)]
    return nn.Sequential(*layers, *([nn.Softplus()] if positive else []))


def cnn(x, target, fit, score, seed, positive):
    torch.manual_seed(seed)
    net = network(positive)
    t = torch.tensor(target, dtype=torch.float32)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    order, train_days = torch.Generator().manual_seed(seed), torch.as_tensor(fit)
    for _ in range(20):
        for batch in train_days[torch.randperm(len(fit), generator=order)].split(64):
            optimizer.zero_grad()
            nn.functional.mse_loss(net(x[batch]).flatten(), t[batch]).backward()
            optimizer.step()
    with torch.inference_mode():
        return net(x[score]).flatten().numpy().astype(float)


def run_market(symbol):
    torch.set_num_threads(1)
    path = fs.OUT / 'cnn_on_plots' / f'{symbol[1:]}.pkl'
    if path.is_file():
        return pd.read_pickle(path)
    start = time.time()
    m = fs.load_markets([symbol])[symbol]
    y, har_terms = m['target'][1], fs.baseline_terms(m)['HAR']
    pictures = {(name, version): images(m, plot, version) for name, version, plot in PLOTS}
    rows = []
    for year, fit, score in m['blocks']:
        har, s2 = fs.least_squares(har_terms, y, fit)
        error = np.log(y) - har
        mu, sd, scale = error[fit].mean(), error[fit].std(), y[fit].mean()
        other = fs.shuffled_days(fit, score, len(y))
        rows.append(fs.daily(m, symbol, year, score, 1, np.full(len(score), scale), setting='without HAR',
                             plot='constant (training mean)', version='', shuffled=False, seed=0))
        for (plot, version), x in pictures.items():
            for shuffled in ((False, True) if (plot, version) in SHUFFLED else (False,)):
                inputs = x[other] if shuffled else x
                for seed in SEEDS:
                    labels = dict(plot=plot, version=version, shuffled=shuffled, seed=seed)
                    f = har[score] + mu + sd * cnn(inputs, (error - mu) / sd, fit, score, seed, False)
                    rows.append(fs.daily(m, symbol, year, score, 1, np.exp(f + s2 / 2), setting='with HAR', **labels))
                    f = scale * cnn(inputs, y / scale, fit, score, seed, True)
                    rows.append(fs.daily(m, symbol, year, score, 1, f, setting='without HAR', **labels))
    out = pd.concat(rows, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_pickle(path)
    print(f'{symbol} done in {(time.time() - start) / 60:.1f} min', flush=True)
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context('spawn')) as pool:
        fs.save(pd.concat(pool.map(run_market, fs.SYMBOLS), ignore_index=True), 'cnn_on_plots.pkl.gz')
