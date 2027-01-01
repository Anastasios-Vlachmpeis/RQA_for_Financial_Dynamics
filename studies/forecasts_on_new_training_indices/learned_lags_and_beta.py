"""Approach 4: a network that learns the lags, β, the cutoff and the memory of the plot while it learns to forecast.

    python learned_lags_and_beta.py [with_har] [without_har]

Model and training come from src/learned_beta_plots, unchanged. New here: the averaged β version, the constant and
shuffled controls, and three seeds. Every fit is saved, so a stopped run continues where it was.
Uses the graphics card if there is one (about 1-2 hours); far too slow for the full run on a laptop processor."""
import sys
import time

import numpy as np
import pandas as pd
import torch

import forecast_setup as fs
from learned_beta_plots import train
from learned_beta_plots.layer import DifferentiableBetaRP

SEEDS = (42, 43, 44)
WINDOW = 126


class AveragedBetaRP(DifferentiableBetaRP):
    """Both directions averaged. Every lag shifts the two days alike, so averaging at the end is the same."""
    def distance_matrix(self, win):
        D = super().distance_matrix(win)
        return 0.5 * (D + D.transpose(-1, -2))


def build(arm):
    model = train.build_arm(window=WINDOW, **arm['model'])
    if arm['beta version'] == 'averaged':
        model.rp.__class__ = AveragedBetaRP
    return model


def arms_with_har():
    """Lags start at 0-3, β at 0.5. 'all days equal' and 'older days fade' are the two memory rules."""
    for memory, fade in (('all days equal', False), ('older days fade', True)):
        yield dict(arm=f'raw series, {memory}', shuffled=False, model=dict(geometry='raw', use_decay=fade))
        yield dict(arm=f'β fixed at 2, {memory}', shuffled=False, model=dict(geometry='euc_rp', use_decay=fade))
        for version in ('averaged', 'two-direction'):
            for shuffled in ((False, True) if fade else (False,)):
                yield dict(arm=f'β learned, {memory}', shuffled=shuffled, version=version,
                           model=dict(geometry='beta_rp', use_decay=fade, beta_init=0.5))


def arms_without_har():
    yield dict(arm='lags 0-3 and β = 2, both fixed', shuffled=False,
               model=dict(geometry='euc_rp', use_decay=False, learn_lags=False))
    for start, beta, memory in (('low', 0.2, 15.0), ('high', 4.0, 90.0)):
        for version in ('averaged', 'two-direction'):
            for shuffled in ((False, True) if start == 'low' else (False,)):
                yield dict(arm=f'β and lags learned, {start} start', shuffled=shuffled, version=version,
                           model=dict(geometry='beta_rp', use_decay=True, learn_lags=True, lag_init='uniform',
                                      beta_init=beta, half_life_init=memory))


TRAINING = {'with_har': dict(epochs=20, batch_size=128),
            'without_har': dict(epochs=40, batch_size=128, lr=2e-3, rp_lr=3e-2, cosine_schedule=True)}


def run(setting):
    folder = fs.OUT / f'learned_lags_and_beta_{setting}'
    folder.mkdir(parents=True, exist_ok=True)
    arms = list(arms_with_har() if setting == 'with_har' else arms_without_har())
    markets = fs.load_markets()
    jobs = [(s, b, a, seed) for seed in SEEDS for s in fs.SYMBOLS for b in markets[s]['blocks'] for a in arms]
    start = time.time()
    for i, (symbol, (year, fit, score), arm, seed) in enumerate(jobs):
        arm['beta version'] = arm.get('version', 'no β learned')
        name = f"{symbol[1:]} {year} {arm['arm']} {arm['beta version']}{' shuffled' if arm['shuffled'] else ''} {seed}"
        path = folder / (name.replace('=', '') + '.pkl')
        if path.is_file():
            continue
        m = markets[symbol]
        y, win = m['target'][1], fs.last_days(m, WINDOW)
        if setting == 'with_har':
            log_forecast, s2 = fs.least_squares(fs.baseline_terms(m)['HAR'], y, fit)
            anchor = log_forecast + s2 / 2
        else:
            anchor = np.log(win[:, -1])
        if arm['shuffled']:
            win = win[fs.shuffled_days(fit, score, len(y))]
        torch.manual_seed(seed)
        model = build(arm)
        sparse = 1e-3 if arm['model'].get('lag_init') == 'uniform' else 0.0
        result = train.fit_fold(model, win, y, anchor, fit, score, seed=seed, lag_entropy_weight=sparse,
                                **TRAINING[setting])
        labels = dict(arm=arm['arm'], version=arm['beta version'], shuffled=arm['shuffled'], seed=seed)
        frame = fs.daily(m, symbol, year, score, 1, result['forecast'].astype(float), **labels)
        pd.to_pickle(dict(daily=frame, learned=dict(symbol=symbol, year=year, **labels, **result['learned'])), path)
        if i % 20 == 0:
            print(f'{setting}: {i + 1}/{len(jobs)} fits, {(time.time() - start) / 60:.1f} min', flush=True)
    done = [pd.read_pickle(p) for p in sorted(folder.glob('*.pkl'))]
    assert len(done) == len(jobs), f'{len(done)} of {len(jobs)} fits present'
    fs.save(pd.concat([d['daily'] for d in done], ignore_index=True), f'learned_lags_and_beta_{setting}.pkl.gz')
    fs.save(pd.DataFrame([d['learned'] for d in done]), f'learned_lags_and_beta_{setting}_values.pkl.gz')
    print(f'{setting}: finished, {len(done)} fits', flush=True)


if __name__ == '__main__':
    print('running on', 'graphics card' if torch.cuda.is_available() else 'processor', flush=True)
    for setting in (sys.argv[1:] or ['with_har', 'without_har']):
        run(setting)
