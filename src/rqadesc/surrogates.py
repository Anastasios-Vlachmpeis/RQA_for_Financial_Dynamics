"""Shuffled and IAAFT copies of one window (see Research/Foundations/IAAFT Recurrence Plots.ipynb)."""
import numpy as np


def shuffle(v, seed):
    return np.random.default_rng(seed).permutation(v)


def iaaft(v, seed, max_rounds=1000):
    """IAAFT copy of a positive series, made on the log scale and returned on the original scale.
    Values exact; strengths of the log series matched approximately. Also returns the strength mismatch."""
    lv = np.log(v)
    rng = np.random.default_rng(seed)
    S = np.fft.rfft(lv)
    target, values = np.abs(S), np.sort(lv)
    phases = rng.uniform(0, 2 * np.pi, len(S)); phases[0] = np.angle(S[0])
    copy = np.empty_like(lv)
    copy[np.argsort(np.fft.irfft(target * np.exp(1j * phases), len(lv)), kind='stable')] = values
    for _ in range(max_rounds):
        fixed = np.fft.irfft(target * np.exp(1j * np.angle(np.fft.rfft(copy))), len(lv))
        new = np.empty_like(lv); new[np.argsort(fixed, kind='stable')] = values
        if np.array_equal(new, copy):
            break
        copy = new
    s = np.abs(np.fft.rfft(copy))[1:]
    mismatch = np.sqrt(np.sum((s - target[1:]) ** 2) / np.sum(target[1:] ** 2))
    return np.exp(copy), mismatch
