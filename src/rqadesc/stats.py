"""Separation (AUC) with cluster bootstrap, simultaneous bands over the β curve, and flatness."""
import numpy as np
from scipy.stats import rankdata

N_BOOT = 1000


def placements(v, grp):
    """v (N, S), grp (N,) in {0, 1}. Returns AUC (S,), VA (nA, S), VB (nB, S): for each regime-1 window the
    share of regime-0 windows below it (ties 1/2), and for each regime-0 window the share of regime-1 above it."""
    a, b = v[grp == 1], v[grp == 0]
    pooled = rankdata(np.r_[a, b], axis=0)
    ra, rb = rankdata(a, axis=0), rankdata(b, axis=0)
    VA = (pooled[:len(a)] - ra) / len(b)
    VB = 1 - (pooled[len(a):] - rb) / len(a)
    return VA.mean(0), VA, VB


def boot_auc(VA, VB, ca, cb, seed=0, n_boot=N_BOOT):
    """Bootstrap AUC by resampling clusters (shared ids across the two groups are resampled together)."""
    ids = np.unique(np.r_[ca, cb])
    ia, ib = np.searchsorted(ids, ca), np.searchsorted(ids, cb)
    C = len(ids)
    sa = np.zeros((C, VA.shape[1])); np.add.at(sa, ia, VA); na = np.bincount(ia, minlength=C)
    sb = np.zeros((C, VB.shape[1])); np.add.at(sb, ib, VB); nb = np.bincount(ib, minlength=C)
    w = np.random.default_rng(seed).multinomial(C, np.full(C, 1 / C), size=n_boot).astype(float)
    auc = VA.mean(0)
    # first-order (DeLong) expansion: AUC - θ ≈ (mean VA - θ) + (mean VB - θ); resample both parts
    return (w @ sa) / (w @ na)[:, None] + (w @ sb) / (w @ nb)[:, None] - auc


def separation(values, grp, clusters, seed=0):
    """values (N, D, R, L) for one metric. Returns auc, sd and the bootstrap draws, all shaped (…, D, R, L)."""
    N = values.shape[0]
    flat = values.reshape(N, -1).astype(float)
    auc, VA, VB = placements(flat, grp)
    cl = np.asarray(clusters)
    boots = boot_auc(VA, VB, cl[grp == 1], cl[grp == 0], seed)
    shp = values.shape[1:]
    return auc.reshape(shp), boots.std(0).reshape(shp), boots.reshape((-1, *shp))


def bands(auc, sd, boots, beta_idx, level=0.95):
    """Simultaneous band over the β entries (axis 0 = dissimilarity) for every (rule, level) curve; pointwise for
    the anchors. Returns lo, hi, flat (R, L) and best-β draws (n_boot, R, L) as indices into beta_idx."""
    sd_ = np.where(sd > 0, sd, np.nan)
    t = np.abs(boots - auc) / sd_
    cmax = np.nanmax(t[:, beta_idx], axis=1)                          # (n_boot, R, L)
    c = np.nanquantile(cmax, level, axis=0)                           # (R, L)
    z = 1.959964
    mult = np.full(auc.shape, z); mult[beta_idx] = c
    half = np.where(sd > 0, mult * sd, 0.0)                         # a constant measure gets a zero-width band
    lo, hi = auc - half, auc + half
    flat = np.nanmax(lo[beta_idx], axis=0) <= np.nanmin(hi[beta_idx], axis=0)
    best = np.argmax(np.abs(boots[:, beta_idx] - 0.5), axis=1)
    return lo, hi, flat, best
