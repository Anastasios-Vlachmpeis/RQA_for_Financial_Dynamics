"""Freeze the reference card: timestamp and sha256 of the card and the code. Refuses to overwrite."""
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = root / 'Research/tables/rqadesc/frozen_card.json'
if out.exists():
    sys.exit(f'{out} exists; not overwriting')
files = [root / 'Research/RQA Measures/00_reference_card.md',
         *sorted((root / 'src/rqadesc').glob('*.py')), root / 'src/geobench/arms.py', root / 'src/geobench/rqa.py',
         root / 'src/geobench/sim.py']
out.parent.mkdir(parents=True, exist_ok=True)
json.dump({'frozen_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
           'sha256': {str(f.relative_to(root)).replace('\\', '/'): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}},
          open(out, 'w'), indent=1, ensure_ascii=False)
print(open(out).read())
