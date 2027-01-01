"""python run_patients.py development|untouched   ->  results/<name>_scores.csv.gz"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
from fills_and_scores import CELLS, RATES, patient_rows
HERE = Path(__file__).resolve().parent

def job(a):
    which, p, cell, rates = a
    return patient_rows(p, np.load(HERE / f"data/{which}_patients.npz")[p], cell, rates)[0]

if __name__ == "__main__":
    which = sys.argv[1]; limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    rates = RATES
    if which == "untouched":
        rates = (json.load(open(HERE / "rules_fixed_before_final_run.json"))["recurrence_rate"],)
    names = np.load(HERE / f"data/{which}_patients.npz").files[:limit]
    jobs = [(which, p, c, rates) for p in names for c in CELLS]
    t, rows = time.time(), []
    with ProcessPoolExecutor(4) as ex:
        for i, f in enumerate(as_completed([ex.submit(job, j) for j in jobs]), 1):
            rows += f.result()
            if i % 20 == 0 or i == len(jobs): print(f"{i}/{len(jobs)}  {time.time()-t:.0f} s", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    out = pd.DataFrame(rows).sort_values(["cell", "patient", "gap", "fill"])
    out.to_csv(HERE / f"results/{which}{'_trial' if limit else ''}_scores.csv.gz", index=False, float_format="%.6g")
