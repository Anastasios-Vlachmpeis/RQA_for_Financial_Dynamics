"""Build the daily panel of the eight new training indices, 2003-2014, from the raw Oxford-Man file.

    python prepare_training_data.py [raw_csv]

Sessions are the exchange's scheduled days plus any other day with data (India and Pakistan trade on a few
unscheduled days). Shortened days are kept. A scheduled day without data stays in the panel as an empty row, so no
63-day window can jump over a gap such as the closure of the Pakistani exchange in late 2008.
Rows of other indices and of 2015 or later are dropped on reading. Needs exchange-calendars==4.13.3."""
import sys
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/raw/oxford_man/oxfordmanrealizedvolatilityindices_20261109.csv'
OUT = ROOT / 'data/processed/training_indices_2003_2014'
EXCHANGE = {'.BSESN': 'XBOM', '.SPX': 'XNYS', '.FCHI': 'XPAR', '.AORD': 'XASX', '.BVSP': 'BVMF', '.KSE': 'XKAR',
            '.MXX': 'XMEX', '.OSEAX': 'XOSL'}


def build(raw_path):
    raw = pd.read_csv(raw_path, low_memory=False)
    raw.insert(0, 'date', pd.to_datetime(raw.pop(raw.columns[0]).astype(str).str[:10]))
    raw = raw[raw.Symbol.isin(EXCHANGE) & raw.date.dt.year.between(2003, 2014)]
    frames, coverage = {}, []
    for symbol, exchange in EXCHANGE.items():
        x = raw[raw.Symbol == symbol].drop(columns='Symbol').set_index('date').sort_index()
        assert x.index.is_unique
        cal = xcals.get_calendar(exchange, start='2003-01-01', end='2014-12-31')
        scheduled = cal.schedule.index
        x = x.assign(observed=True).reindex(scheduled.union(x.index).rename('date'))
        x['observed'] = x.observed.eq(True)
        x['scheduled'] = x.index.isin(scheduled)
        x['shortened'] = x.index.isin(cal.early_closes.union(cal.late_opens))
        x['usable'] = x.observed & (x[['rv5', 'bv', 'rsv']] > 0).all(axis=1) & (x.rsv < x.rv5)
        frames[symbol] = x
        coverage.append(dict(symbol=symbol, sessions=len(x), usable=int(x.usable.sum()),
                             without_data=int((~x.observed).sum()), unscheduled=int((~x.scheduled).sum()),
                             shortened=int((x.shortened & x.usable).sum())))
    return pd.concat(frames, names=['Symbol', 'date']), pd.DataFrame(coverage)


if __name__ == '__main__':
    panel, coverage = build(Path(sys.argv[1]) if len(sys.argv) > 1 else RAW)
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUT / 'panel.csv')
    coverage.to_csv(OUT / 'coverage.csv', index=False)
    print(coverage.to_string(index=False))
