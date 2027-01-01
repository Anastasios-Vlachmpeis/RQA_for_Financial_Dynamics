"""Loading the summary tables and the figures shared by the notebooks (NumPy, pandas, Matplotlib only)."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

METRIC_COLORS = {'RR': '#8a8a8a', 'DET': '#257de0', 'L': '#00b894', 'ENTR': '#6a4ce2', 'LAM': '#f47230',
                 'TT': '#ec4647', 'ASYM': '#f2a600', 'Lmax': '#008a17', 'LAM_h': '#ee7fac', 'TT_h': '#7a5c00'}
RULE_ORDER = ['fixed threshold', 'fixed density', 'FAN', 'mutual FAN']
RULE_COLORS = {'fixed threshold': '#257de0', 'fixed density': '#f47230', 'FAN': '#00b894', 'mutual FAN': '#6a4ce2'}
RENAMED = {'fixed radius': 'fixed threshold'}      # the frozen code and the saved tables use the older name
LOG_X = -2.7          # where the log-Euclidean anchor is drawn on β axes

plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 9})


def tables_dir(root):
    return Path(root) / 'Research/tables/rqadesc'


def read(root, name):
    f = pd.read_csv(tables_dir(root) / name)
    return f.replace({'rule': RENAMED}) if 'rule' in f else f


def beta_axis(ax):
    ticks = [LOG_X, -2, -1, 0, 1, 2, 3, 4, 5, 6]
    ax.set_xticks(ticks, ['log-E', '-2', '-1', '0', '1', '2\n(raw E)', '3', '4', '5', '6'])
    ax.axvline(-2.35, color='0.8', lw=0.8)
    ax.set_xlim(LOG_X - 0.4, 6.3)


def curves(ax, sep, metrics, band=True, ylim=(0, 1), title=None):
    """Separation (AUC) against β for several metrics, with the simultaneous band; log-E as a hollow marker."""
    for m in metrics:
        s = sep[sep.metric == m]
        b = s[s.beta.notna()].sort_values('beta')
        c = METRIC_COLORS.get(m, 'k')
        ax.plot(b.beta, b.auc, color=c, lw=1.6, label=m)
        if band:
            ax.fill_between(b.beta, b.lo, b.hi, color=c, alpha=0.15, lw=0)
        lg = s[s.diss == 'Euclidean (log)']
        if len(lg):
            ax.errorbar([LOG_X], lg.auc, yerr=[lg.auc - lg.lo, lg.hi - lg.auc], fmt='o', mfc='white', color=c, ms=5, lw=1)
    ax.axhline(0.5, color='k', lw=0.8, ls=':')
    ax.set_ylim(*ylim)
    beta_axis(ax)
    if title:
        ax.set_title(title)


def heat(ax, sep, metric, rule, vmax=0.5):
    """AUC - 0.5 over β (x) and level k (y) for one metric and rule."""
    s = sep[(sep.metric == metric) & (sep.rule == rule) & sep.beta.notna()]
    piv = s.pivot_table(index='k', columns='beta', values='auc') - 0.5
    im = ax.imshow(piv.to_numpy(), aspect='auto', origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                   extent=[piv.columns.min(), piv.columns.max(), -0.5, len(piv) - 0.5])
    ax.set_yticks(range(len(piv)), piv.index)
    ax.set_xlabel('β'); ax.set_ylabel('k (level)'); ax.grid(False)
    return im
