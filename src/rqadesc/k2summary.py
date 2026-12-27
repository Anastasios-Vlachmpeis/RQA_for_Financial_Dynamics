"""Tables for the K2 add-on (see Research/RQA Measures/00b_K2_addendum.md).

    python -m rqadesc.k2summary <results_dir> <sensitivity_results_dir> <tables_dir>"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from geobench import sim
from . import data, geometry as g, stats
from .run import VARIANTS
from .summarise import index_frame, real_groups

L_I, DET_I = g.METRICS.index('L'), g.METRICS.index('DET')


def load(res, name):
    d = pickle.load(open(Path(res) / f'{name}.pkl', 'rb'))
    d['K2'] = np.load(Path(res) / f'K2_{name}.npy')
    d['ok'] = np.load(Path(res) / f'K2ok_{name}.npy')
    d['values'] = np.load(Path(res) / f'{name}.npy', mmap_mode='r')
    return d


def concat(res, names):
    ds = [load(res, n) for n in names]
    out = dict(K2=np.concatenate([d['K2'] for d in ds]), ok=np.concatenate([d['ok'] for d in ds]),
               values=np.concatenate([np.asarray(d['values']) for d in ds]),
               meta=pd.concat([d['meta'] for d in ds], ignore_index=True), diss=ds[0]['diss'], ks=ds[0]['ks'])
    return out


def compare(name, d, grp, clusters, rows_sep, rows_curve, values=None):
    keep = grp >= 0
    v = np.asarray(d['K2'] if values is None else values, dtype=float)[keep]
    auc, sd, boots = stats.separation(v, grp[keep], np.asarray(clusters)[keep], seed=99)
    beta_idx = np.flatnonzero(~np.isnan(g.DISS_BETA[np.array(d['diss'])]))
    lo, hi, flat, best = stats.bands(auc, sd, boots, beta_idx)
    rows_sep.append(index_frame(d['diss'], d['ks']).assign(comparison=name, metric='K2', auc=auc.ravel(), sd=sd.ravel(),
                                                           lo=lo.ravel(), hi=hi.ravel()))
    betas = g.DISS_BETA[np.array(d['diss'])][beta_idx]
    a_b = auc[beta_idx]
    for ri, rule in enumerate(g.RULES):
        for li, k in enumerate(d['ks']):
            rows_curve.append(dict(comparison=name, metric='K2', rule=rule, k=k, flat=bool(flat[ri, li]),
                                   best_beta=betas[np.argmax(np.abs(a_b[:, ri, li] - 0.5))],
                                   auc_min=a_b[:, ri, li].min(), auc_max=a_b[:, ri, li].max(),
                                   auc_raw=auc[0, ri, li], auc_log=auc[1, ri, li]))


def link(name, d, grp, rows):
    """Per setting: share of windows where K2 is estimable, rank correlation with L and DET (estimable windows),
    and K2 medians per group."""
    K, ok = d['K2'].astype(float), d['ok']
    Lv = np.asarray(d['values'][..., L_I], dtype=float); Dv = np.asarray(d['values'][..., DET_I], dtype=float)
    N = len(K)
    Kf, okf, Lf, Df = K.reshape(N, -1), ok.reshape(N, -1), Lv.reshape(N, -1), Dv.reshape(N, -1)
    out = dict(coverage=okf.mean(0), rho_L=np.full(Kf.shape[1], np.nan), rho_DET=np.full(Kf.shape[1], np.nan),
               med0=np.full(Kf.shape[1], np.nan), med1=np.full(Kf.shape[1], np.nan))
    for j in range(Kf.shape[1]):
        m = okf[:, j] & np.isfinite(Lf[:, j]) & np.isfinite(Df[:, j])
        if m.sum() > 20:
            rk, rl, rd = rankdata(Kf[m, j]), rankdata(Lf[m, j]), rankdata(Df[m, j])
            out['rho_L'][j] = np.corrcoef(rk, rl)[0, 1] if rl.std() > 0 and rk.std() > 0 else np.nan
            out['rho_DET'][j] = np.corrcoef(rk, rd)[0, 1] if rd.std() > 0 and rk.std() > 0 else np.nan
        out['med0'][j] = np.median(Kf[grp == 0, j]); out['med1'][j] = np.median(Kf[grp == 1, j])
    rows.append(index_frame(d['diss'], d['ks']).assign(dataset=name, **out))


def residualise(d):
    out = np.empty(d['K2'].shape, np.float32)
    meta = d['meta']
    for sym, idx in meta.groupby('symbol').indices.items():
        X = np.column_stack([np.ones(len(idx)), meta.iloc[idx][['har1', 'har5', 'har22']].to_numpy()])
        Y = d['K2'][idx].astype(float).reshape(len(idx), -1)
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        out[idx] = (Y - X @ coef).reshape(d['K2'][idx].shape)
    return out


def main(res, res_s, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sep, cur, lk = [], [], []
    for gen in data.GENERATORS:
        d = load(res, f'P1_{gen}'); grp = d['meta'].regime.to_numpy()
        compare(f'P1 {gen}', d, grp, d['meta'].cluster, sep, cur)
        link(f'P1 {gen}', d, grp, lk)
    for i, cond in enumerate(sim.CONDITIONS):
        d = load(res, 'P1_persistence' if i == 0 else f'P3_c{i}')
        compare(f'P3 {cond["name"]}', d, d['meta'].regime.to_numpy(), d['meta'].cluster, sep, cur)
    d = concat(res, [f'P5_{s[1:]}' for s in data.SYMBOLS]); meta = d['meta']
    resid = residualise(d)
    for cname, grp in real_groups(meta).items():
        compare(f'P5 {cname}', d, grp, meta.cluster, sep, cur)
        compare(f'P5 {cname}, level removed', d, grp, meta.cluster, sep, cur, values=resid)
    link('P5 high/low', d, meta.high.to_numpy(), lk)
    for vname in VARIANTS:
        for gen in data.GENERATORS:
            d = load(res_s, f'S_{vname}_P1_{gen}')
            compare(f'S {vname} P1 {gen}', d, d['meta'].regime.to_numpy(), d['meta'].cluster, sep, cur)
        d = concat(res_s, [f'S_{vname}_P5_{s[1:]}' for s in data.SYMBOLS])
        for cname, grp in real_groups(d['meta']).items():
            compare(f'S {vname} P5 {cname}', d, grp, d['meta'].cluster, sep, cur)
    pd.concat(sep).round(5).to_csv(out / 'separation_K2.csv.gz', index=False)
    pd.DataFrame(cur).round(5).to_csv(out / 'curves_K2.csv.gz', index=False)
    pd.concat(lk).round(5).to_csv(out / 'k2_link.csv.gz', index=False)
    # timing
    rows = []
    for gen in data.GENERATORS:
        d = load(res, f'P2_{gen}'); meta = d['meta']
        base = index_frame(d['diss'], d['ks'])
        for off, idx in sorted(meta.groupby('offset').indices.items()):
            rows.append(base.assign(generator=gen, offset=off, mean=d['K2'][idx].astype(float).mean(0).ravel()))
    pd.concat(rows).round(5).to_csv(out / 'timing_K2.csv.gz', index=False)
    # surrogates
    rows = []
    for src in [f'P1_{gen}' for gen in data.GENERATORS] + [f'P5_{s[1:]}' for s in data.SYMBOLS]:
        d = load(res, f'P4_{src}'); orig = d['orig']
        v = d['K2'].astype(float).reshape(len(orig), 41, *d['K2'].shape[1:])
        o, sh, ia = v[:, 0], v[:, 1:21], v[:, 21:41]
        z_ia = (o - ia.mean(1)) / np.where(ia.std(1) > 0, ia.std(1), np.nan)
        z_sh = (o - sh.mean(1)) / np.where(sh.std(1) > 0, sh.std(1), np.nan)
        grp = orig.regime.to_numpy() if 'regime' in orig else orig.high.to_numpy()
        base = index_frame(d['diss'], d['ks'])
        for gv in (0, 1):
            s_ = grp == gv
            rows.append(base.assign(source=src, group=gv, n=int(s_.sum()),
                                    z_iaaft_med=np.nanmedian(z_ia[s_], 0).ravel(), inside_iaaft=np.nanmean(np.abs(z_ia[s_]) < 2, 0).ravel(),
                                    z_shuf_med=np.nanmedian(z_sh[s_], 0).ravel(), inside_shuf=np.nanmean(np.abs(z_sh[s_]) < 2, 0).ravel()))
    pd.concat(rows).round(5).to_csv(out / 'surrogates_K2.csv.gz', index=False)


if __name__ == '__main__':
    main(*sys.argv[1:4])
