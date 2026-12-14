"""Write the frozen protocol before validation and test are read.
Run: python -m geobench.freeze <out_dir>   (src on the path). Refuses to overwrite an existing freeze."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from geobench import arms, phase_b, readers

MODULES = ['arms.py', 'rqa.py', 'readers.py', 'stats.py', 'phase_b.py', 'panel.py']


def spec():
    here = Path(__file__).parent
    return {
        'frozen_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'arms': {'dissimilarities': list(arms.DISSIMILARITIES), 'thresholds': list(arms.THRESHOLDS),
                 'control': 'Euclidean (log) global plots shuffled within fit and within score',
                 'm': arms.M, 'tau': arms.TAU, 'window': arms.W, 'recurrence_rate': arms.RR, 'fan_k': arms.FAN_K},
        'targets': {'B1 onset': f'22-day mean log rv5 crosses the training {phase_b.HIGH_Q:.0%} quantile within {phase_b.HORIZON} sessions, from a day below it',
                    'B2 jump cluster': f'(rv5 - bv)/rv5 above the training {phase_b.JUMP_Q:.0%} quantile on any of the next {phase_b.HORIZON} sessions'},
        'readers': {'CNN + HAR': f'HAR-logistic logit + CNN increment (head starts at zero), {len(phase_b.SEEDS)} seeds averaged, '
                                 'Adam 1e-3, batch 64, 10 epochs, no early stopping',
                    'RQA + HAR (logistic)': 'DET, L, Lmax, ENTR, LAM, TT, LAM_h, TT_h + HAR terms, L2 logistic, C = 1',
                    'reference': 'HAR only (logistic)'},
        'holdout': {'fit': '2003-2014', **{k: f'{a}-{b}' for k, (a, b) in phase_b.HOLDOUT.items()}},
        'tests': {'primary_loss': 'log-loss', 'paired': 'Diebold-Mariano per market, Newey-West 5 lags, Holm over 15 per reference',
                  'references': ['Euclidean (raw) · global', 'Euclidean (log) · global'],
                  'decision_rule': 'beats if 95% bootstrap CI over markets of the mean loss difference is below zero, '
                                   'Holm-significantly better in >= 4 of 8 markets and worse in none',
                  'mcs': 'Hansen-Lunde-Nason T_max, 10%, moving-block bootstrap (block 10, 2000 draws)'},
        'code_sha256': {m: hashlib.sha256((here / m).read_bytes()).hexdigest() for m in MODULES},
    }


if __name__ == '__main__':
    path = Path(sys.argv[1]) / 'frozen_spec.json'
    if path.exists():
        sys.exit(f'{path} exists: the protocol is already frozen')
    path.write_text(json.dumps(spec(), indent=2, ensure_ascii=False), encoding='utf-8')
    print(path)
