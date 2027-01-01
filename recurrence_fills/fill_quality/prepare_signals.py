"""Cut one 8-minute ECG + PPG piece per patient at 125 Hz and save all pieces in two small files.

data/development_patients.npz   33 BIDMC patients that were already used for tuning the recurrence fill
data/untouched_patients.npz     60 VitalDB patients that no earlier run had used

The patients are listed in patients_used.json. The signals are not in the repository; README.md says where to get them.

    python prepare_signals.py            build both files for the listed patients
    python prepare_signals.py download   first download the 60 VitalDB recordings (needs `pip install vitaldb`)
    python prepare_signals.py choose     repeat the choice of the 60 VitalDB cases and compare it with the list

How the 60 VitalDB cases were chosen, set before any result: shuffle the downloaded cases (seed 2027), take the
8 minutes starting at 40 % of the recording, average every 4 samples (500 to 125 Hz), and keep the first 60 cases
whose piece is complete, has no flat stretch longer than 1 s and is not clipped (under 1 % of samples at the minimum
or maximum), in both signals. The choice depends on which cases were downloaded, so `choose` only gives the same list
with the same collection of files.
"""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BIDMC = HERE.parent / "data/raw/bidmc"              # bidmc_01_Signals.csv, ...
VITALDB = HERE.parent / "data/vitaldb/snuadc"       # case_0001.npz, ... with PPG and ECG at 500 Hz in "values"
N = 60000  # 8 minutes at 125 Hz


def bidmc_piece(patient):
    f = BIDMC / f"bidmc_{patient:02d}_Signals.csv"
    with open(f) as lines:
        names = [s.strip() for s in lines.readline().split(",")]
    a = np.genfromtxt(f, delimiter=",", skip_header=1, usecols=[names.index("II"), names.index("PLETH")])
    return a[:N].astype(np.float32)


def vitaldb_piece(file):
    """Columns ECG, PPG; None if the recording is too short."""
    v = np.load(file)["values"]
    s = int(0.4 * len(v))
    piece = v[s:s + 4 * N, [1, 0]].astype(np.float64)
    return piece.reshape(N, 4, 2).mean(1) if len(piece) == 4 * N else None


def usable(v):
    if not np.isfinite(v).all() or v.std() == 0:
        return False
    change = np.flatnonzero(np.concatenate([[True], np.diff(v) != 0, [True]]))
    at_limit = np.mean((v == v.min()) | (v == v.max()))
    return np.diff(change).max() <= 125 and at_limit < 0.01


def choose_vitaldb_cases(how_many=60):
    files = sorted(VITALDB.glob("case_????.npz"))
    chosen = []
    for i in np.random.default_rng(2027).permutation(len(files)):
        if len(chosen) == how_many:
            break
        try:
            piece = vitaldb_piece(files[i])
        except Exception as e:
            print("unreadable", files[i].name, e)
            continue
        if piece is not None and usable(piece[:, 0]) and usable(piece[:, 1]):
            chosen.append(int(files[i].stem[5:]))
    return chosen


def download_vitaldb(cases):
    import vitaldb
    VITALDB.mkdir(parents=True, exist_ok=True)
    tracks = ["SNUADC/PLETH", "SNUADC/ECG_II"]
    for case in cases:
        file = VITALDB / f"case_{case:04d}.npz"
        if not file.exists():
            values = vitaldb.VitalFile(case, tracks).to_numpy(tracks, 1 / 500)
            np.savez_compressed(file, values=np.asarray(values, dtype=np.float32))
            print("downloaded", file.name, flush=True)


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "build"
    if task not in ("build", "download", "choose"):
        raise SystemExit(__doc__)
    used = json.loads((HERE / "patients_used.json").read_text())
    development, untouched = used["development_bidmc_patients"], used["untouched_vitaldb_cases"]
    if task == "choose":
        print("same cases in the same order as patients_used.json:", choose_vitaldb_cases() == untouched)
        raise SystemExit
    if task == "download":
        download_vitaldb(untouched)
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/development_patients.npz",
                        **{f"patient_{p:02d}": bidmc_piece(p) for p in development})
    print("development", len(development))
    np.savez_compressed(HERE / "data/untouched_patients.npz",
                        **{f"case_{c:04d}": vitaldb_piece(VITALDB / f"case_{c:04d}.npz").astype(np.float32)
                           for c in untouched})
    print("untouched", len(untouched))
