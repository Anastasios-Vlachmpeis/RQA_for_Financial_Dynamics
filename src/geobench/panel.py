"""One continuous 2003–2019 panel for the 8 retained indices, built with the same rules as
Research/Main/Index_training_panel.ipynb (exchange schedule, early closes and late opens flagged,
missing values left missing). Used only for the frozen validation and test runs.
Run: python -m geobench.panel <repo_root>   (needs exchange-calendars==4.13.3)."""
import sys
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd

MARKETS = {'.AEX': 'XAMS', '.BFX': 'XBRU', '.FCHI': 'XPAR', '.FTSE': 'XLON',
           '.GDAXI': 'XETR', '.IBEX': 'XMAD', '.OSEAX': 'XOSL', '.SSMI': 'XSWX'}


def build(root):
    raw = pd.read_csv(root / 'data/raw/oxford_man/oxfordmanrealizedvolatilityindices_20261109.csv')
    raw = raw.rename(columns={'Unnamed: 0': 'date'})
    raw = raw.loc[raw.Symbol.isin(MARKETS)].copy()
    raw['date'] = pd.to_datetime(raw.date.str[:10])
    raw = raw.set_index(['date', 'Symbol']).sort_index()
    frames = {}
    for symbol, mic in MARKETS.items():
        cal = xcals.get_calendar(mic, start='2003-01-01', end='2019-12-31')
        x = raw.xs(symbol, level='Symbol')[['rv5', 'bv', 'rsv', 'close_price']]
        x = x.assign(observed=True).reindex(cal.schedule.index.rename('date'))
        x['observed'] = x.observed.eq(True)
        x['regular_session'] = ~x.index.isin(cal.early_closes.union(cal.late_opens))
        frames[symbol] = x
    panel = pd.concat(frames, names=['Symbol', 'date'])
    out = root / 'data/processed/european_indices/panel_2003_2019.csv'
    panel.to_csv(out)
    return out


if __name__ == '__main__':
    print(build(Path(sys.argv[1])))
