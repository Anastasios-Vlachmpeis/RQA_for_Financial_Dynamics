"""One picture of all approaches: change in QLIKE against HAR's own baseline, with 95% intervals over the indices."""
import matplotlib.pyplot as plt

COLOUR = {'no β': '#666666', 'averaged': '#257de0', 'two-direction': '#f47230'}
MARK = {'no β': 's', 'averaged': 'o', 'two-direction': 'D'}


def intervals(ax, table, label, title):
    """One line per setting. Settings with two β versions share a line, averaged above two-direction."""
    names = list(dict.fromkeys(table[label]))
    for y, name in enumerate(names):
        part = table[table[label] == name]
        for _, r in part.iterrows():
            v = r.version if r.version in COLOUR else 'no β'
            shift = 0 if len(part) == 1 else (-0.17 if v == 'averaged' else 0.17)
            ax.plot([r.low, r.high], [y + shift] * 2, color=COLOUR[v], lw=2, solid_capstyle='round')
            ax.plot(r['change %'], y + shift, MARK[v], color=COLOUR[v], ms=8, mec='white', mew=1.5)
    ax.axvline(0, color='#191919', lw=1)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_title(title, loc='left', fontsize=10, color='#191919')
    ax.set_xlabel('change in forecast error (QLIKE), %', color='#666666')
    ax.grid(axis='x', color='#e6e6e6', lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors='#666666', length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)


def legend(fig):
    handles = [plt.Line2D([], [], color=COLOUR[v], marker=MARK[v], ms=8, mec='white', lw=2) for v in COLOUR]
    fig.legend(handles, ['no β, or β = 2', 'β averaged', 'β two-direction'], ncol=3, frameon=False, loc='upper left')
