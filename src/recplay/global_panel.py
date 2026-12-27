"""Global low-correlation Oxford-Man panel split (Dev 3+5 vs Eval 3+4).

Split built strictly from 2003-2014 training correlations (2015-2019 untouched):
- dev_twins  (3): .BSESN, .SPX, .FCHI
- dev_core   (5): .AORD, .BVSP, .KSE, .MXX, .OSEAX
- eval_twins (3): .NSEI, .RUT, .IBEX          (paired 1-to-1 with dev_twins)
- eval_unseen(4): .HSI, .KS11, .N225, .SSEC   (max |corr(dlog_rv5, lag ±1)| <= 0.195 vs all 8 dev)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / 'data' / 'processed' / 'global_lowcorr_split.json'
RAW_OXFORD_PATH = ROOT / 'data' / 'raw' / 'oxford_man' / 'oxfordmanrealizedvolatilityindices_20261109.csv'

DEV_TWINS: Tuple[str, ...] = ('.BSESN', '.SPX', '.FCHI')
DEV_CORE: Tuple[str, ...] = ('.AORD', '.BVSP', '.KSE', '.MXX', '.OSEAX')
EVAL_TWINS: Tuple[str, ...] = ('.NSEI', '.RUT', '.IBEX')
EVAL_UNSEEN: Tuple[str, ...] = ('.HSI', '.KS11', '.N225', '.SSEC')

DEV_SYMBOLS: Tuple[str, ...] = DEV_TWINS + DEV_CORE
EVAL_SYMBOLS: Tuple[str, ...] = EVAL_TWINS + EVAL_UNSEEN
ALL_SYMBOLS: Tuple[str, ...] = DEV_SYMBOLS + EVAL_SYMBOLS

TWIN_PAIRS: Tuple[Tuple[str, str], ...] = (
    ('.BSESN', '.NSEI'),
    ('.SPX', '.RUT'),
    ('.FCHI', '.IBEX'),
)

GROUP_MAP: Dict[str, Tuple[str, ...]] = {
    'dev_twins': DEV_TWINS,
    'dev_core': DEV_CORE,
    'dev': DEV_SYMBOLS,
    'eval_twins': EVAL_TWINS,
    'eval_unseen': EVAL_UNSEEN,
    'eval': EVAL_SYMBOLS,
    'all': ALL_SYMBOLS,
}

PERIOD_BOUNDS: Dict[str, Tuple[int, int]] = {
    '2003-2014': (2003, 2014),
    '2015-2019': (2015, 2019),
    '2003-2019': (2003, 2019),
}


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))


def load_global_panel(
    group: str = 'dev',
    period: str = '2003-2014',
    csv_path: Path = RAW_OXFORD_PATH,
) -> Dict[str, pd.DataFrame]:
    """Load strictly positive rv5 series per symbol for the requested split group and period.

    Each returned DataFrame is indexed by trading date (`date`) with columns:
    `rv5`, `log_rv5`, `nobs`, `gap_days` (calendar days since previous valid observation).
    """
    if group not in GROUP_MAP:
        raise ValueError(f'Unknown group {group!r}; expected one of {tuple(GROUP_MAP)}')
    if period not in PERIOD_BOUNDS:
        raise ValueError(f'Unknown period {period!r}; expected one of {tuple(PERIOD_BOUNDS)}')

    symbols = GROUP_MAP[group]
    y0, y1 = PERIOD_BOUNDS[period]

    date_col = pd.read_csv(csv_path, nrows=0).columns[0]
    raw = pd.read_csv(csv_path, usecols=[date_col, 'Symbol', 'rv5', 'nobs'], low_memory=False)
    sub = raw.loc[raw['Symbol'].isin(symbols)].copy()
    sub['date'] = pd.to_datetime(sub[date_col].astype(str).str.slice(0, 10), errors='coerce')
    sub['rv5'] = pd.to_numeric(sub['rv5'], errors='coerce')
    sub['nobs'] = pd.to_numeric(sub['nobs'], errors='coerce')
    sub = sub[
        sub['date'].dt.year.between(y0, y1)
        & np.isfinite(sub['rv5'])
        & (sub['rv5'] > 0.0)
    ]

    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        g = (
            sub.loc[sub['Symbol'] == sym, ['date', 'rv5', 'nobs']]
            .drop_duplicates(subset=['date'])
            .sort_values('date')
            .set_index('date')
        )
        g['log_rv5'] = np.log(g['rv5'].to_numpy(dtype=np.float64))
        g['gap_days'] = g.index.to_series().diff().dt.days.fillna(1).astype(int)
        out[sym] = g
    return out
