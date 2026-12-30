"""What is compared and which settings may be tried. Fixed before any scored day was looked at."""
import numpy as np

from geobench import arms

MARKETS = '.AEX .BFX .FCHI .FTSE .GDAXI .IBEX .OSEAX .SSMI'.split()     # change this line for a new index list

SERIES = ('Series (raw)', 'Series (log)')
PLOTS = ('Euclidean (raw)', 'Euclidean (log)', 'β = 1', 'β = 5')        # all with a fixed 10% recurrence rate
NEW_INPUTS = (*SERIES, 'β = 1', 'β = 5')     # not in the benchmark (its β plots averaged the two directions)
INPUTS = SERIES + PLOTS
SHUFFLED = {'Shuffled series': 'Series (log)', 'Shuffled plot': 'Euclidean (log)'}      # control: its source input

LEARNING_RATES = (0.0003, 0.001, 0.003)
EPOCHS = (5, 10, 20)
DEFAULT = (0.001, 10)              # the setting used for every plot in the geometry benchmark
SEEDS = range(5)
TUNE_SEED = 100


def beta_matrix(states, beta):
    """The original β-divergence in both directions, not averaged: D[i, j] = d(state i | state j), summed over the
    m coordinates. Dividing each window by its geometric mean only rescales D, so it does not change the plot."""
    s = states / np.exp(np.log(states).mean((1, 2), keepdims=True))
    x, y = s, np.swapaxes(s, 1, 2)
    if beta == 1:
        return (s * np.log(s) - s).sum(2)[:, :, None] - x @ np.log(y) + s.sum(2)[:, None, :]
    p = (s ** beta).sum(2)
    return p[:, :, None] / (beta * (beta - 1)) + p[:, None, :] / beta - x @ y ** (beta - 1) / (beta - 1)


def beta_plots(x, ends, beta, batch=2000):
    """0/1 β plots with a 10% recurrence rate over both halves together. Row = first argument, column = second."""
    off = ~np.eye(arms.N_STATES, dtype=bool)
    out = np.empty((len(ends), arms.N_STATES, arms.N_STATES), dtype=np.uint8)
    for i in range(0, len(ends), batch):
        D = beta_matrix(arms.embed_windows(x, ends[i:i + batch]), beta)
        eps = np.quantile(D[:, off], arms.RR, axis=1)
        out[i:i + batch] = (D <= eps[:, None, None]) & off
    return out


def window_input(x, ends, name):
    """The input for each window ending at a day in `ends`: 63 values, or a 60 x 60 plot of the same 63 values."""
    if name.startswith('β'):
        return beta_plots(x, ends, float(name.split('=')[1]))
    if name in PLOTS:
        return arms.plots(x, ends, (name, 'global'))
    s = np.log(x) if name == 'Series (log)' else np.asarray(x, float)
    return s[np.asarray(ends)[:, None] + np.arange(-arms.W + 1, 1)]


def scale(inputs, train):
    """Series are standardized with one mean and SD from the training windows. Plots are 0/1 and stay as they are."""
    if inputs.ndim == 3:
        return inputs
    return ((inputs - inputs[train].mean()) / inputs[train].std()).astype(np.float32)


def shuffled(inputs, parts, seed):
    """Give each day the input of another day in the same part, so the input carries no information about the day."""
    rng = np.random.default_rng(seed)
    out = inputs.copy()
    for part in parts:
        out[part] = inputs[rng.permutation(part)]
    return out


def time_blocks(ends, fit, n_blocks=3, gap=None):
    """Tuning splits inside the training days: hold out each of three blocks in time in turn. Training days closer
    than `gap` sessions to the held-out block are dropped, so no window or label overlaps it."""
    gap = arms.W + 5 if gap is None else gap
    out = []
    for held in np.array_split(fit, n_blocks):
        far = (ends[fit] < ends[held[0]] - gap) | (ends[fit] > ends[held[-1]] + gap)
        out.append((fit[far], held))
    return out
