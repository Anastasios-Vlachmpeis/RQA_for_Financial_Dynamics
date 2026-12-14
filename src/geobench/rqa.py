"""Vectorised RQA for batches of binary plots, symmetric or not."""
import numpy as np

MEASURES = ['DET', 'L', 'Lmax', 'ENTR', 'LAM', 'TT', 'LAM_h', 'TT_h']
_layouts = {}


def _layout(n):
    """Flat indices that lay out all off-diagonals, all columns and all rows, each segment followed by a
    separator (index -1) so runs never cross segments."""
    if n not in _layouts:
        grid = np.arange(n * n).reshape(n, n)
        def join(segs):
            return np.concatenate([np.append(s, -1) for s in segs])
        diags = [np.diagonal(grid, k) for k in range(-(n - 1), n) if k != 0]
        _layouts[n] = (join(diags), join(grid.T), join(grid))
    return _layouts[n]


def _run_hist(flat, idx, max_len):
    """Histogram of run lengths of True along each row of flat[:, idx] (separators are False)."""
    seq = np.where(idx >= 0, flat[:, np.maximum(idx, 0)], False).astype(np.int8)
    seq = np.pad(seq, ((0, 0), (1, 1)))
    d = np.diff(seq, axis=1)
    rows_s, starts = np.nonzero(d == 1)
    _, ends = np.nonzero(d == -1)
    lengths = ends - starts
    hist = np.zeros((len(flat), max_len + 1), dtype=np.int64)
    np.add.at(hist, (rows_s, lengths), 1)
    return hist


def rqa_batch(R, lmin=2):
    """Measures in MEASURES order for each plot in R (B, n, n). Lines of length >= lmin count."""
    B, n, _ = R.shape
    flat = R.reshape(B, -1).astype(bool)
    di, co, ro = _layout(n)
    lens = np.arange(n + 1)
    out = np.zeros((B, len(MEASURES)))
    for j, (idx, kind) in enumerate([(di, 'diag'), (co, 'vert'), (ro, 'horiz')]):
        h = _run_hist(flat, idx, n)
        pts = (h * lens).sum(1)
        long = h[:, lmin:]
        long_pts = (long * lens[lmin:]).sum(1)
        n_long = long.sum(1)
        share = np.divide(long_pts, pts, out=np.zeros(B), where=pts > 0)
        mean_len = np.divide(long_pts, n_long, out=np.zeros(B), where=n_long > 0)
        if kind == 'diag':
            p = np.divide(long, n_long[:, None], out=np.zeros_like(long, float), where=n_long[:, None] > 0)
            entr = -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)).sum(1)
            lmax = np.where(h > 0, lens, 0).max(1)
            out[:, 0:4] = np.column_stack([share, mean_len, lmax, entr])
        elif kind == 'vert':
            out[:, 4:6] = np.column_stack([share, mean_len])
        else:
            out[:, 6:8] = np.column_stack([share, mean_len])
    return out
