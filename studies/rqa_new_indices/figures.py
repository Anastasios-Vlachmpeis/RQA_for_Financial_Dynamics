"""Figures of the study, drawn from the saved tables."""
import matplotlib.pyplot as plt
import numpy as np

import market_windows as mw
import rule_against_beta as rb
import scorecard
import threshold_rules as tr

INK, SOFT, GRID = '#191919', '#666666', '#e6e6e6'
VERSION = {'averaged': ('#257de0', 'o'), 'two-direction': ('#f47230', 'D')}
RULE = {'microstate entropy': '#6a4ce2', 'fixed recurrence rate': '#00b894', 'FAN': '#f2a600', 'fixed threshold': '#ec4647'}
DASH = {'microstate entropy': '-', 'fixed recurrence rate': '--', 'FAN': '-.', 'fixed threshold': ':'}


def tidy(ax, title, axis='y'):
    ax.set_title(title, loc='left', fontsize=10, color=INK)
    ax.grid(axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=SOFT, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)


def ratios(table):
    """Rule swap / β swap per measure, one panel per set of rules."""
    sets = list(scorecard.RULE_SETS)
    fig, axes = plt.subplots(1, len(sets), figsize=(17, 3.9), sharey=True, sharex=True)
    for ax, name in zip(axes, sets):
        for y, m in enumerate(rb.SIX):
            for version, (colour, mark) in VERSION.items():
                r = table[(table.rules == name) & (table.measure == m) & (table.version == version)].iloc[0]
                yy = y + (-.16 if version == 'averaged' else .16)
                ax.plot([r.low, r.high], [yy, yy], color=colour, lw=2, solid_capstyle='round')
                ax.plot(r.ratio, yy, mark, color=colour, ms=8, mec='white', mew=1.5, label=version if y == 0 else None)
        ax.axvline(1, color=INK, lw=1)
        ax.set_xscale('log'); ax.set_xticks([.7, 1, 1.5, 2], ['0.7', '1', '1.5', '2']); ax.set_xlim(.65, 2.3); ax.minorticks_off()
        tidy(ax, name.replace(', without', ',\nwithout'), 'x')
        ax.set_xlabel('rule swap / β swap', color=SOFT)
    axes[0].set_yticks(range(len(rb.SIX)), rb.SIX); axes[0].set_ylim(5.5, -.5)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, frameon=False, loc='upper left')
    fig.tight_layout(rect=(0, 0, 1, .93))
    return fig


def chosen_rate(table):
    """Recurrence rate that microstate entropy picks, by β."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    t = table[table.dissimilarity.str.startswith('β')]
    for version, (colour, mark) in VERSION.items():
        s = t[t.version == version]
        b = s.dissimilarity.str[4:].astype(float)
        ax.plot(b, 100 * s.average, color=colour, lw=2, marker=mark, ms=8, mec='white', label=version)
    ax.set_ylim(0, 60); ax.set_xlabel('β', color=SOFT); ax.set_ylabel('recurrence rate, %', color=SOFT)
    tidy(ax, 'Average recurrence rate picked by microstate entropy'); ax.legend(frameon=False, ncol=2, loc='lower left')
    fig.tight_layout()
    return fig


def separation(table, measure, comparison='high vs low volatility'):
    """AUC over β for the four rules at the same fullness, as is and with the level removed."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.7), sharey=True)
    t = table[(table.indices == 'all eight') & (table.comparison == comparison) & (table.measure == measure) & table.beta.notna()
              & table.setting.isin(['own', 'equally full'])]
    for ax, (version, values) in zip(axes, [(v, x) for x in ('as is', 'level removed') for v in tr.VERSIONS]):
        for rule, colour in RULE.items():
            s = t[(t.version == version) & (t['values'] == values) & (t.rule == rule)].sort_values('beta')
            ax.plot(s.beta, s.auc, color=colour, lw=2, ls=DASH[rule], label=rule)
        ax.axhline(.5, color=INK, lw=1)
        tidy(ax, f'{version}, {values}'); ax.set_xlabel('β', color=SOFT)
    axes[0].set_ylabel(f'separation by {measure} (AUC)', color=SOFT)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc='upper left')
    fig.tight_layout(rect=(0, 0, 1, .92))
    return fig


def example(symbol='.SPX', date='2011-09-30', beta=1.0):
    """The same window under the four rules, as normally used (10%) and equally full, in both versions."""
    import pickle
    rv, meta = mw.load_market(symbol)
    i = int((meta.date - np.datetime64(date)).abs().argmin())
    win = mw.windows_of(rv / np.nanmedian(rv), meta.end.iloc[[i]])
    saved = pickle.load(open(mw.OUT / 'measures' / f'{symbol[1:]}.pkl', 'rb'))
    d = 2 + list(tr.BETAS).index(beta)
    shown = [(rb.RADIUS, '10%'), ('fixed recurrence rate', '10%'), ('FAN', '10%'), rb.OWN, (rb.RADIUS, 'equally full'),
             ('fixed recurrence rate', 'equally full'), ('FAN', 'equally full')]
    fig, axes = plt.subplots(2, len(shown), figsize=(17, 6.6))
    for row, version in enumerate(tr.VERSIONS):
        D = tr.distances(tr.states(win), np.array([beta]))[version][0, 2]
        R = np.zeros((len(tr.PLOTS), *D.shape), bool)
        v = tr.VERSIONS.index(version)
        tr.all_plots(D, saved['radius'][v, d], tr.SHARES, saved['full'], saved['full_beta'][v, d], R)
        for ax, rule in zip(axes[row], shown):
            P = R[tr.PLOTS.index(rule)]
            ax.imshow(P, cmap='Greys', origin='lower', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'{scorecard.current_name(rule[0])}\n{"own cutoff" if rule == rb.OWN else rule[1]}, here {100 * P.sum() / (60 * 59):.0f}%', fontsize=9, color=INK)
        axes[row, 0].set_ylabel(version, color=INK)
    fig.suptitle(f'{symbol[1:]}, 63 days to {meta.date.iloc[i]:%d %B %Y}, β = {beta:g}. The last number is the recurrence rate of this plot.', fontsize=10, x=.01, ha='left')
    fig.tight_layout()
    return fig
