"""Runs the 120 scenarios on all cores, one file per scenario, so progress is saved. 15 to 20 minutes on 4 cores."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '1')
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import beta_search as B
OUT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file()) / 'outputs/beta_range_search/raw'
def job(k):
    f = OUT / f'scenario_{k:03d}.pkl'
    if not f.exists(): f.write_bytes(pickle.dumps(B.run(k, 400)))
    return k
if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else None) as ex:
        for i, k in enumerate(ex.map(job, range(120)), 1):
            if i % 10 == 0: print(f'{i} of 120 scenarios done', flush=True)
    (OUT.parent / 'results.pkl').write_bytes(pickle.dumps([pickle.loads((OUT / f'scenario_{k:03d}.pkl').read_bytes()) for k in range(120)]))
