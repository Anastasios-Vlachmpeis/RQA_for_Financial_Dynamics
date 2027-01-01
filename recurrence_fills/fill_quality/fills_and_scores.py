"""Hide one stretch of a signal, fill it in eight ways, and score every fill without looking at the hidden values.

One row per (patient, gap, fill): the real error, the recurrence-plot scores and the simple checks.
Every score is arranged so that HIGHER means "looks like a better fill".
"""
import numpy as np
from numba import njit
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import CubicSpline

# signal, decimation of 125 Hz, gap length, context for the neighbour search, embedding (m, tau), max shift of the decoy
CELLS = {
    "ECG, 0.2 s gaps": dict(channel=0, decimate=1, gap=25, context=62, m=5, tau=8, fs=125),
    "ECG, 0.6 s gaps": dict(channel=0, decimate=1, gap=75, context=62, m=5, tau=8, fs=125),
    "PPG, 1 s gaps": dict(channel=1, decimate=2, gap=62, context=62, m=4, tau=12, fs=62.5),
    "PPG, 3 s gaps": dict(channel=1, decimate=2, gap=187, context=62, m=4, tau=12, fs=62.5),
}
GAPS_PER_PATIENT = 30
RATES = (0.02, 0.05, 0.10)   # recurrence rates tried during development
SIDE = 25                    # intact states kept on each side of the gap
LINE_IN = 10                 # a line "reaches" the gap if its last 10 states next to the gap are all recurrent
REAL_FILLS = ["average of 8 closest", "single closest", "low rank", "linear", "spline"]
DECOYS = ["random stretch", "random stretch, ends joined", "closest, wrong timing"]


# ---------- fills ----------
def join_ends(seg, left, right):
    """Add a straight ramp so that the segment meets the observed values on both sides."""
    return seg + np.linspace(left - seg[0], right - seg[-1], len(seg))


def low_rank(w, hole, rank, rows, n_iter=60):
    """Repeat: cut the delay matrix to the given rank, average its anti-diagonals, put the known values back."""
    x = w.copy()
    x[hole] = np.interp(np.flatnonzero(hole), np.flatnonzero(~hole), w[~hole])
    n, cols = len(w), len(w) - rows + 1
    pos = np.arange(rows)[:, None] + np.arange(cols)[None]
    count = np.bincount(pos.ravel())
    for _ in range(n_iter):
        H = x[pos]
        val, vec = np.linalg.eigh(H @ H.T)
        U = vec[:, -rank:]
        new = np.bincount(pos.ravel(), (U @ (U.T @ H)).ravel()) / count
        step = np.abs(new[hole] - x[hole]).max()
        x[hole] = new[hole]
        if step < 1e-4:
            break
    return x[hole]


def make_fills(x, a, g, C, hist, windows, rng, fs):
    """x: signal with the gap [a, a+g) still in it but never read here. hist: earlier record, used as the library."""
    b = a + g
    ctx = np.r_[x[a - C:a], x[b:b + C]].astype(np.float32)
    keep = np.r_[0:C, C + g:2 * C + g]
    d = ((windows[:, keep] - ctx) ** 2).mean(1)
    near = np.argpartition(d, 7)[:8]
    near = near[np.argsort(d[near])]
    donors = np.stack([hist[j + C:j + C + g] for j in near])
    w = np.exp(-d[near] / max(d[near[0]], 1e-12))
    avg = (w[:, None] * donors).sum(0) / w.sum()
    left, right = x[a - 1], x[b]
    t = np.r_[a - 60:a, b:b + 60]
    ctx_lr = 2 * max(g, 90)
    lo, hi = a - ctx_lr, min(b + ctx_lr, len(x))
    seg = x[lo:hi].copy(); hole = np.zeros(hi - lo, bool); hole[a - lo:b - lo] = True; seg[hole] = 0
    r = rng.integers(C, len(hist) - g - C)
    rand = hist[r:r + g]
    shift = int(round(rng.uniform(0.1, 0.3) * fs)) * rng.choice([-1, 1])
    s = int(np.clip(near[0] + C + shift, 0, len(hist) - g))
    fills = {
        "average of 8 closest": avg,
        "single closest": donors[0],
        "low rank": low_rank(seg, hole, 10, min(100, len(seg) // 3)),
        "linear": np.interp(np.arange(a, b), t, x[t]),
        "spline": CubicSpline(t, x[t])(np.arange(a, b)),
        "random stretch": rand,
        "random stretch, ends joined": join_ends(rand, left, right),
        "closest, wrong timing": join_ends(hist[s:s + g], left, right),
    }
    spread = np.sqrt(((donors - avg) ** 2 * w[:, None]).sum(0) / w.sum()).mean()
    return fills, d[near[0]], spread, avg


# ---------- recurrence plot of the filled stretch against the patient's earlier record ----------
@njit(cache=True, fastmath=True)
def distances(seg, lib, m, tau):
    """Squared distance of every state of seg (rows) to every state of lib (columns)."""
    n, N = len(seg) - (m - 1) * tau, len(lib) - (m - 1) * tau
    D = np.zeros((n, N), np.float32)
    for i in range(n):
        for k in range(m):
            v = seg[i + k * tau]
            for j in range(N):
                u = v - lib[j + k * tau]
                D[i, j] += u * u
    return D


@njit(cache=True, fastmath=True)
def plot_scores(D, eps2, first_gap, n_gap):
    """Threshold the distances into a recurrence plot and measure it. Rows first_gap .. first_gap+n_gap-1 touch the gap.

    Returns the line continuity across the gap, and RR, DET, LAM, ENTR of the rows that touch the gap.
    """
    n, N = D.shape
    R = np.zeros((n, N), np.uint8)
    for i in range(n):
        for j in range(N):
            R[i, j] = D[i, j] <= eps2
    last = first_gap + n_gap
    both = np.zeros(2); one = np.zeros(2)
    for d in range(-first_gap + LINE_IN, N - last - LINE_IN):
        if d + first_gap - LINE_IN < 0:
            continue
        came = True
        for i in range(first_gap - LINE_IN, first_gap):
            if R[i, i + d] == 0:
                came = False; break
        left = True
        for i in range(last, last + LINE_IN):
            if R[i, i + d] == 0:
                left = False; break
        if came or left:
            s = 0
            for i in range(first_gap, last):
                s += R[i, i + d]
            f = s / n_gap
            one[0] += f; one[1] += 1
            if came and left:
                both[0] += f; both[1] += 1
    cont = both[0] / both[1] if both[1] >= 5 else (one[0] / one[1] if one[1] > 0 else 0.0)
    G = R[first_gap:last]
    points = G.sum()
    hist_len = np.zeros(n_gap + 1)
    for d in range(-n_gap + 1, N):
        run = 0
        for i in range(n_gap):
            j = i + d
            if 0 <= j < N and G[i, j]:
                run += 1
            else:
                hist_len[run] += 1; run = 0
        hist_len[run] += 1
    vert = 0
    for j in range(N):
        run = 0
        for i in range(n_gap):
            if G[i, j]:
                run += 1
            else:
                if run >= 2: vert += run
                run = 0
        if run >= 2: vert += run
    on_lines, lines = 0.0, 0.0
    for l in range(2, n_gap + 1):
        on_lines += l * hist_len[l]; lines += hist_len[l]
    ent = 0.0
    for l in range(2, n_gap + 1):
        if hist_len[l] > 0:
            p = hist_len[l] / lines; ent -= p * np.log(p)
    p = max(points, 1)
    return cont, points / (n_gap * N), on_lines / p, vert / p, ent


def states(x, m, tau):
    return np.stack([x[k * tau:len(x) - (m - 1 - k) * tau] for k in range(m)], 1)


def patient_rows(name, signal, cell, rates=RATES, seed=0, keep_examples=0):
    c = CELLS[cell]
    g, C, m, tau, dec = c["gap"], c["context"], c["m"], c["tau"], c["decimate"]
    x = signal[:, c["channel"]].astype(np.float64)
    if dec > 1:
        x = x[:len(x) // dec * dec].reshape(-1, dec).mean(1)
    n_hist = int(0.6 * len(x))
    x = (x - x[:n_hist].mean()) / x[:n_hist].std()
    hist = x[:n_hist]
    rng = np.random.default_rng([seed, sum(map(ord, name + cell))])
    windows = np.ascontiguousarray(sliding_window_view(hist.astype(np.float32), g + 2 * C))
    span = (m - 1) * tau
    lib = hist[-int(120 * c["fs"]):].astype(np.float32)          # last 2 minutes of the earlier record
    before = hist[:-len(lib)]
    # thresholds: the distance at which intact earlier states reach the wanted recurrence rate against lib
    A, B = states(before, m, tau), states(lib.astype(float), m, tau)
    A, B = A[rng.choice(len(A), 600, False)], B[rng.choice(len(B), 3000, False)]
    D2 = ((A[:, None] - B[None]) ** 2).sum(-1)
    eps2 = {r: np.float32(np.quantile(D2, r)) for r in rates}
    lead, n_gap = span + SIDE, g + span                            # rows: SIDE intact, n_gap touching, SIDE intact
    cut = lambda s: s.astype(np.float32)
    def measure(piece):
        D = distances(cut(piece), lib, m, tau)
        return {r: plot_scores(D, eps2[r], SIDE, n_gap) for r in rates}
    # what intact stretches of the same length look like
    spots = rng.integers(lead, len(before) - g - SIDE - span, 60)
    intact = [measure(before[s - lead:s + g + SIDE + span]) for s in spots]
    ref = {r: np.array([e[r][1:] for e in intact]) for r in rates}
    ref_std = np.array([before[s:s + g].std() for s in spots])
    ref_rough = np.array([np.abs(np.diff(before[s - 1:s + g + 1])).mean() for s in spots])
    typical_step = np.sort(np.abs(np.diff(before)))[int(0.5 * len(before)):].mean()
    edge = max(lead + 5, 2 * max(g, 90)) + 5
    grid = np.linspace(n_hist + edge, len(x) - edge - g, GAPS_PER_PATIENT).astype(int)
    rows, examples = [], []
    for q, a in enumerate(grid):
        b = a + g
        fills, near_d, spread, avg = make_fills(x, a, g, C, hist, windows, rng, c["fs"])
        if q < keep_examples:
            examples.append(dict(a=a, truth=x[a - 150:b + 150].copy(), fills=fills))
        for f, v in fills.items():
            y = x[a - lead - 5:b + SIDE + span + 5].copy(); o = a - lead - 5
            y[a - o:b - o] = v
            win = np.r_[x[a - C:a], v, x[b:b + C]].astype(np.float32)
            row = dict(cell=cell, patient=name, gap=q, fill=f, error=np.abs(v - x[a:b]).mean())
            row["check: smooth joins"] = -(abs(v[0] - x[a - 1]) + abs(x[b] - v[-1])) / typical_step
            e = np.r_[x[a - 1], v, x[b]]
            row["check: usual size and roughness"] = -0.5 * (abs(v.std() - ref_std.mean()) / ref_std.std()
                                                            + abs(np.abs(np.diff(e)).mean() - ref_rough.mean()) / ref_rough.std())
            row["check: distance to closest earlier stretch"] = -float(((windows - win) ** 2).mean(1).min())
            row["check: agrees with the 8 closest"] = -np.abs(v - avg).mean()
            row["check: 8 closest agree with each other"] = -spread
            row["check: how close the closest is"] = -near_d
            for r, (cont, *s) in measure(y[a - o - lead:b - o + SIDE + span]).items():
                z = np.abs(np.array(s) - ref[r].mean(0)) / np.maximum(ref[r].std(0), 1e-6)
                row[f"plot: unbroken lines @{r}"] = cont
                row[f"plot: recurrence rate @{r}"] = s[0]
                row[f"plot: usual RR, DET, LAM, ENTR @{r}"] = -z.mean()
            rows.append(row)
    return rows, examples
