"""Turn the raw results (one row per window and setting) into compact tables for the notebooks.

    python -m rqadesc.summarise <results_dir> <tables_dir> [parts]"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from geobench import sim
from . import data, geometry as g, stats

SEP_METRICS = [m for m in g.METRICS if not m.startswith('J_')]


def load(res, name):
    d = pickle.load(open(Path(res) / f'{name}.pkl', 'rb'))
    d['values'] = np.load(Path(res) / f'{name}.npy', mmap_mode='r')
    return d


def concat(res, names):
    ds = [load(res, n) for n in names]
    return dict(values=np.concatenate([np.asarray(d['values']) for d in ds]),
                meta=pd.concat([d['meta'] for d in ds], ignore_index=True), diss=ds[0]['diss'], ks=ds[0]['ks'])


def index_frame(diss, ks):
    D, R, L = np.meshgrid(np.arange(len(diss)), np.arange(len(g.RULES)), np.arange(len(ks)), indexing='ij')
    return pd.DataFrame(dict(diss=[g.DISS[diss[i]] for i in D.ravel()], beta=g.DISS_BETA[np.array(diss)][D.ravel()],
                             rule=[g.RULES[i] for i in R.ravel()], k=np.array(ks)[L.ravel()]))


def compare(name, d, grp, clusters, rows_sep, rows_curve, values=None):
    """Separation tables for one comparison (grp 1 vs 0; windows with grp < 0 are dropped)."""
    keep = grp >= 0
    beta_idx = np.flatnonzero(~np.isnan(g.DISS_BETA[np.array(d['diss'])]))
    base = index_frame(d['diss'], d['ks'])
    betas = g.DISS_BETA[np.array(d['diss'])][beta_idx]
    vals_all = d['values'] if values is None else values
    for mi, metric in enumerate(g.METRICS):
        if metric not in SEP_METRICS:
            continue
        v = np.asarray(vals_all[keep][..., mi], dtype=float)
        auc, sd, boots = stats.separation(v, grp[keep], np.asarray(clusters)[keep], seed=mi)
        lo, hi, flat, best = stats.bands(auc, sd, boots, beta_idx)
        rows_sep.append(base.assign(comparison=name, metric=metric, auc=auc.ravel(), sd=sd.ravel(),
                                    lo=lo.ravel(), hi=hi.ravel()))
        bb = betas[best]                                           # (n_boot, R, L)
        a_b = auc[beta_idx]
        for ri, rule in enumerate(g.RULES):
            for li, k in enumerate(d['ks']):
                rows_curve.append(dict(comparison=name, metric=metric, rule=rule, k=k, flat=bool(flat[ri, li]),
                                       n1=int((grp[keep] == 1).sum()), n0=int((grp[keep] == 0).sum()),
                                       best_beta=betas[np.argmax(np.abs(a_b[:, ri, li] - 0.5))],
                                       best_lo=np.quantile(bb[:, ri, li], 0.025), best_hi=np.quantile(bb[:, ri, li], 0.975),
                                       auc_min=a_b[:, ri, li].min(), auc_max=a_b[:, ri, li].max(),
                                       auc_raw=auc[0, ri, li], auc_log=auc[1, ri, li]))


def medians(name, d, grp, rows):
    base = index_frame(d['diss'], d['ks'])
    for gv in (0, 1):
        v = np.asarray(d['values'][grp == gv], dtype=float)
        q = np.nanquantile(v, [0.25, 0.5, 0.75], axis=0)            # (3, D, R, L, M)
        for mi, metric in enumerate(g.METRICS):
            rows.append(base.assign(dataset=name, group=gv, metric=metric, q25=q[0, ..., mi].ravel(),
                                    median=q[1, ..., mi].ravel(), q75=q[2, ..., mi].ravel()))


def residualise(d):
    """Remove the three HAR terms from every value, per market (OLS with intercept)."""
    out = np.empty(d['values'].shape, np.float32)
    meta = d['meta']
    for sym, idx in meta.groupby('symbol').indices.items():
        X = np.column_stack([np.ones(len(idx)), meta.iloc[idx][['har1', 'har5', 'har22']].to_numpy()])
        Y = np.asarray(d['values'][idx], dtype=float).reshape(len(idx), -1)
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        out[idx] = (Y - X @ coef).reshape((len(idx), *d['values'].shape[1:]))
    return out


def real_groups(meta):
    crisis = meta.episode.isin(['2008–09 crisis', '2011–12 euro crisis'])
    calm = meta.episode.isin(['calm 2005–06', 'calm 2013–14'])
    return {'high vs low volatility': meta.high.to_numpy(),
            'jump-heavy vs rest': meta.jump_heavy.to_numpy(),
            'crisis vs calm episodes': np.where(crisis, 1, np.where(calm, 0, -1))}


def main(res, out, parts):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows_sep, rows_curve, rows_med = [], [], []
    if 'P1' in parts:
        for gen in data.GENERATORS:
            d = load(res, f'P1_{gen}')
            grp = d['meta'].regime.to_numpy()
            compare(f'P1 {gen}', d, grp, d['meta'].cluster, rows_sep, rows_curve)
            medians(f'P1 {gen}', d, grp, rows_med)
    if 'P3' in parts:
        for i, cond in enumerate(sim.CONDITIONS):
            d = load(res, 'P1_persistence' if i == 0 else f'P3_c{i}')
            compare(f'P3 {cond["name"]}', d, d['meta'].regime.to_numpy(), d['meta'].cluster, rows_sep, rows_curve)
    if 'P5' in parts:
        d = concat(res, [f'P5_{s[1:]}' for s in data.SYMBOLS])
        meta = d['meta']
        resid = residualise(d)
        for cname, grp in real_groups(meta).items():
            compare(f'P5 {cname}', d, grp, meta.cluster, rows_sep, rows_curve)
            compare(f'P5 {cname}, level removed', d, grp, meta.cluster, rows_sep, rows_curve, values=resid)
        medians('P5 high/low', d, meta.high.to_numpy(), rows_med)
        # event study around onsets of high states, k = 6
        li = d['ks'].index(6)
        ev = meta.days_from_onset.notna().to_numpy()
        sub = meta[ev].assign(off=meta.days_from_onset[ev].astype(int))
        vals = np.asarray(d['values'][ev][:, :, :, li], dtype=float)
        rows = []
        for off, idx in sub.groupby('off').indices.items():
            m_, s_ = vals[idx].mean(0), vals[idx].std(0) / np.sqrt(len(idx))
            for di, dn in enumerate(d['diss']):
                for ri, rule in enumerate(g.RULES):
                    for mi, metric in enumerate(g.METRICS):
                        rows.append((off, g.DISS[dn], g.DISS_BETA[dn], rule, metric, m_[di, ri, mi], s_[di, ri, mi], len(idx)))
        pd.DataFrame(rows, columns=['offset', 'diss', 'beta', 'rule', 'metric', 'mean', 'se', 'n']).to_csv(out / 'event_study.csv.gz', index=False)
        # level correlation and redundancy
        rows = []
        for sym, idx in meta.groupby('symbol').indices.items():
            har = meta.har22.to_numpy()[idx]
            v = np.asarray(d['values'][idx], dtype=float).reshape(len(idx), -1)
            rk = np.apply_along_axis(lambda c: pd.Series(c).rank().to_numpy(), 0, np.c_[har, v])
            rk = (rk - rk.mean(0)) / (rk.std(0) + 1e-12)
            rows.append((rk[:, 1:] * rk[:, :1]).mean(0))
        base = index_frame(d['diss'], d['ks'])
        corr = np.mean(rows, axis=0).reshape(*d['values'].shape[1:])
        pd.concat([base.assign(metric=m, corr_level=corr[..., mi].ravel()) for mi, m in enumerate(g.METRICS)]) \
            .to_csv(out / 'level_correlation.csv.gz', index=False)
        red = []
        for ri, rule in enumerate(g.RULES):
            v = np.asarray(d['values'][:, :, ri, li], dtype=float)          # (N, D, M)
            for di in range(len(d['diss'])):
                c = pd.DataFrame(v[:, di], columns=g.METRICS).corr('spearman')
                for a in g.METRICS:
                    for b in g.METRICS:
                        red.append(('metric', rule, g.DISS[d['diss'][di]], a, b, c.loc[a, b]))
            for mi, m in enumerate(g.METRICS):
                for di in range(2, len(d['diss']) - 1):
                    r_ = spearmanr(v[:, di, mi], v[:, di + 1, mi]).statistic
                    red.append(('next β', rule, g.DISS[d['diss'][di]], m, m, r_))
        pd.DataFrame(red, columns=['kind', 'rule', 'diss', 'a', 'b', 'spearman']).to_csv(out / 'redundancy.csv.gz', index=False)
    if 'P2' in parts:
        rows = []
        for gen in data.GENERATORS:
            d = load(res, f'P2_{gen}')
            meta = d['meta']
            v = np.asarray(d['values'], dtype=float)
            mean = np.stack([v[idx].mean(0) for _, idx in sorted(meta.groupby('offset').indices.items())])
            base = index_frame(d['diss'], d['ks'])
            for oi, off in enumerate(sorted(meta.offset.unique())):
                for mi, m in enumerate(g.METRICS):
                    rows.append(base.assign(generator=gen, offset=off, metric=m, mean=mean[oi, ..., mi].ravel()))
        pd.concat(rows).to_csv(out / 'timing.csv.gz', index=False)
    if 'P4' in parts:
        rows = []
        for src in [f'P1_{gen}' for gen in data.GENERATORS] + [f'P5_{s[1:]}' for s in data.SYMBOLS]:
            d = load(res, f'P4_{src}')
            meta, orig = d['meta'], d['orig']
            v = np.asarray(d['values'], dtype=float).reshape(len(orig), 1 + 2 * 20, *d['values'].shape[1:])
            o, sh, ia = v[:, 0], v[:, 1:21], v[:, 21:41]
            z_ia = (o - ia.mean(1)) / np.where(ia.std(1) > 0, ia.std(1), np.nan)
            z_sh = (o - sh.mean(1)) / np.where(sh.std(1) > 0, sh.std(1), np.nan)
            grp = orig.regime.to_numpy() if 'regime' in orig else orig.high.to_numpy()
            matched = (orig.endpoint_gap < orig.endpoint_gap.median()).to_numpy()
            mm = meta[meta.kind == 'IAAFT'].groupby('orig').mismatch.mean().to_numpy()
            base = index_frame(d['diss'], d['ks'])
            for gv in (0, 1):
                for subset, sel in (('all', np.ones(len(orig), bool)), ('ends matched', matched)):
                    s_ = (grp == gv) & sel
                    for mi, m in enumerate(g.METRICS):
                        zi, zs = z_ia[s_][..., mi], z_sh[s_][..., mi]
                        rows.append(base.assign(source=src, group=gv, subset=subset, metric=m, n=int(s_.sum()),
                                                z_iaaft_med=np.nanmedian(zi, 0).ravel(),
                                                z_iaaft_q10=np.nanquantile(zi, 0.1, 0).ravel(),
                                                z_iaaft_q90=np.nanquantile(zi, 0.9, 0).ravel(),
                                                inside_iaaft=np.nanmean(np.abs(zi) < 2, 0).ravel(),
                                                z_shuf_med=np.nanmedian(zs, 0).ravel(),
                                                inside_shuf=np.nanmean(np.abs(zs) < 2, 0).ravel(),
                                                mismatch=mm[s_].mean()))
        pd.concat(rows).to_csv(out / 'surrogates.csv.gz', index=False)
    if 'S' in parts:
        from .run import VARIANTS
        for vname in VARIANTS:
            for gen in data.GENERATORS:
                d = load(res, f'S_{vname}_P1_{gen}')
                compare(f'S {vname} P1 {gen}', d, d['meta'].regime.to_numpy(), d['meta'].cluster, rows_sep, rows_curve)
            d = concat(res, [f'S_{vname}_P5_{s[1:]}' for s in data.SYMBOLS])
            for cname, grp in real_groups(d['meta']).items():
                compare(f'S {vname} P5 {cname}', d, grp, d['meta'].cluster, rows_sep, rows_curve)
    if 'FAN' in parts:
        rows = []
        for name in [f'P1_{gen}' for gen in data.GENERATORS] + ['P5']:
            d = concat(res, [f'P5_{s[1:]}' for s in data.SYMBOLS]) if name == 'P5' else load(res, name)
            v = d['values']; meta = d['meta']
            jr, jl = g.METRICS.index('J_raw'), g.METRICS.index('J_log')
            rng_ = meta.range_mean.to_numpy()
            for di, dn in enumerate(d['diss']):
                for ri, rule in enumerate(g.RULES):
                    for li, k in enumerate(d['ks']):
                        a = np.asarray(v[:, di, ri, li, jr], dtype=float); b = np.asarray(v[:, di, ri, li, jl], dtype=float)
                        rho = spearmanr(a, rng_).statistic if rule in ('FAN', 'mutual FAN') and np.ptp(a) > 0 else np.nan
                        rows.append((name, g.DISS[dn], g.DISS_BETA[dn], rule, k, *np.quantile(a, [0.25, 0.5, 0.75]),
                                     *np.quantile(b, [0.25, 0.5, 0.75]), rho))
        pd.DataFrame(rows, columns=['dataset', 'diss', 'beta', 'rule', 'k', 'J_raw_q25', 'J_raw_med', 'J_raw_q75',
                                    'J_log_q25', 'J_log_med', 'J_log_q75', 'spearman_range']).to_csv(out / 'fan_overlap.csv.gz', index=False)
    tag = '_'.join(parts)
    if rows_sep:
        pd.concat(rows_sep).round(5).to_csv(out / f'separation_{tag}.csv.gz', index=False)
        pd.DataFrame(rows_curve).round(5).to_csv(out / f'curves_{tag}.csv.gz', index=False)
    if rows_med:
        pd.concat(rows_med).round(5).to_csv(out / f'medians_{tag}.csv.gz', index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
