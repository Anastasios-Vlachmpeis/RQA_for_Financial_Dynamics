"""Tables of the study, from the saved measures.

    python summarise.py"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import market_windows as mw
import rule_against_beta as rb
import threshold_rules as tr
from rqadesc import stats
from rqadesc.summarise import residualise

TABLES = mw.OUT / 'tables'
SEPARATION = ['RR', *rb.SIX, 'ASYM', 'K2']
NEW_SIX = [s for s in mw.SYMBOLS if s not in mw.ALREADY_USED]
LINES = ['DET', 'L', 'ENTR', 'LAM', 'TT']


def load_real():
    parts = [pickle.load(open(mw.OUT / 'measures' / f'{s[1:]}.pkl', 'rb')) for s in mw.SYMBOLS]
    values = np.concatenate([np.load(mw.OUT / 'measures' / f'{s[1:]}.npy') for s in mw.SYMBOLS])
    chosen = np.concatenate([np.load(mw.OUT / 'measures' / f'{s[1:]}_chosen_by_entropy.npy') for s in mw.SYMBOLS])
    return values, chosen, pd.concat([p['meta'] for p in parts], ignore_index=True), parts[0]['full']


def frame(betas, shape):
    """Labels for values of shape (dissimilarities, plots)."""
    names = tr.dissimilarity_names(betas)
    d, p = np.indices(shape)
    return pd.DataFrame(dict(dissimilarity=np.array(names)[d.ravel()], beta=np.r_[np.nan, np.nan, betas][d.ravel()],
                             rule=[tr.PLOTS[i][0] for i in p.ravel()], setting=[tr.PLOTS[i][1] for i in p.ravel()]))


def auc_draws(v, group, cluster):
    """stats.separation, without the rare draws that hold no window of one kind (the turbulent quarters are few)."""
    with np.errstate(invalid='ignore'):
        auc, _, boots = stats.separation(v, group, np.asarray(cluster))
    boots = boots[np.isfinite(boots.reshape(len(boots), -1)).all(1)]
    return auc, boots.std(0), boots


def separation(values, group, cluster, betas=tr.BETAS, measures=SEPARATION):
    """AUC with a 95% interval that holds for the whole β curve at once (pointwise for the two Euclidean distances)."""
    k, out = group >= 0, []
    for vi, version in enumerate(tr.VERSIONS):
        for m in measures:
            v = np.asarray(values[k][:, vi, ..., tr.MEASURES.index(m)], float)[:, :, None]     # (windows, D, 1, plots)
            auc, sd, boots = auc_draws(v, group[k], np.asarray(cluster)[k])
            lo, hi, *_ = stats.bands(auc, sd, boots, np.arange(2, v.shape[1]))
            out.append(frame(betas, auc[:, 0].shape).assign(version=version, measure=m, auc=auc.ravel(), low=lo.ravel(), high=hi.ravel()))
    return pd.concat(out, ignore_index=True)


def _separation_job(job):
    part, version_of_values, comparison = job
    v, _, meta, _ = load_real()
    if version_of_values == 'level removed':
        v = residualise(dict(values=v, meta=meta))
    if part == 'six new indices':
        k = meta.symbol.isin(NEW_SIX).to_numpy(); v, meta = v[k], meta[k].reset_index(drop=True)
    t = separation(v, mw.comparisons(meta)[comparison], meta.quarter)
    return t.assign(indices=part, values=version_of_values, comparison=comparison)


def chosen_rates(chosen, meta, betas=tr.BETAS):
    """Recurrence rate that microstate entropy picks: by β, and its separation between kinds of windows."""
    names, rows = tr.dissimilarity_names(betas), []
    code, weights = rb.quarter_weights(meta.quarter)
    X = np.column_stack([np.ones(len(meta)), pd.get_dummies(meta.symbol).to_numpy(float)[:, 1:]])
    for vi, version in enumerate(tr.VERSIONS):
        for d, name in enumerate(names):
            r = chosen[:, vi, d].astype(float)
            row = dict(version=version, dissimilarity=name, average=r[:, 0].mean(), low_10=np.quantile(r[:, 0], .1),
                       high_90=np.quantile(r[:, 0], .9), entropy=r[:, 1].mean(), plateau_width=(r[:, 3] - r[:, 2]).mean())
            for c, grp in mw.comparisons(meta).items():
                for kind in ('as is', 'level removed'):
                    y = r[:, 0].copy()
                    if kind == 'level removed':
                        for s in np.unique(meta.symbol):
                            i = (meta.symbol == s).to_numpy()
                            H = np.column_stack([np.ones(i.sum()), meta.loc[i, ['har1', 'har5', 'har22']]])
                            y[i] -= H @ np.linalg.lstsq(H, y[i], rcond=None)[0]
                    k = grp >= 0
                    auc, sd, _ = auc_draws(y[k][:, None], grp[k], meta.quarter.to_numpy()[k])
                    row[f'{c}, {kind}'] = auc[0]; row[f'{c}, {kind}, half width'] = 1.96 * sd[0]
                    if kind == 'as is':
                        row[f'{c}, difference in average'] = r[grp == 1, 0].mean() - r[grp == 0, 0].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def regime_medians(values, meta):
    rows = []
    for c, grp in mw.comparisons(meta).items():
        for g in (1, 0):
            med = np.median(values[grp == g], 0)
            for vi, version in enumerate(tr.VERSIONS):
                for mi, m in enumerate(tr.MEASURES[:13]):
                    rows.append(frame(tr.BETAS, med.shape[1:3]).assign(version=version, comparison=c, group=g, measure=m, median=med[vi, :, :, mi].ravel()))
    return pd.concat(rows, ignore_index=True)


def onset(values, meta):
    """Average of each measure by days since volatility rose above its high mark. Windows end on that day."""
    k = meta.days_from_onset.notna().to_numpy()
    off, rows = meta.days_from_onset[k].astype(int).to_numpy(), []
    v = values[k]
    for o in np.unique(off):
        mean = v[off == o].mean(0)
        for vi, version in enumerate(tr.VERSIONS):
            for m in ('LAM', 'DET', 'ASYM'):
                rows.append(frame(tr.BETAS, mean.shape[1:3]).assign(version=version, day=o, measure=m, mean=mean[vi, :, :, tr.MEASURES.index(m)].ravel()))
    t = pd.concat(rows, ignore_index=True)
    return t[t.beta.isin([0, 1, 4]) & t.setting.isin(['10%', 'own', 'equally full'])]


def links(values, meta):
    """Rank correlation, within each index and averaged: K2 with L, entropy rule with each rule, neighbouring β."""
    rows = []
    groups = [i for i in meta.groupby('symbol').indices.values()]
    def corr(a, b):
        out = []
        for i in groups:
            x, y = rankdata(a[i], axis=0), rankdata(b[i], axis=0)
            x, y = x - x.mean(0), y - y.mean(0)
            with np.errstate(all='ignore'):
                out.append((x * y).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0)))
        return np.nanmean(out, 0) if np.isfinite(out).any() else np.full(a.shape[1], np.nan)
    at = tr.MEASURES.index
    for vi, version in enumerate(tr.VERSIONS):
        v = values[:, vi]
        for p, (rule, setting) in enumerate(tr.PLOTS):
            base = dict(version=version, rule=rule, setting=setting)
            k2 = corr(v[:, :, p, at('K2')], v[:, :, p, at('L')])
            for d, name in enumerate(tr.dissimilarity_names()):
                rows.append(dict(base, kind='K2 with L', dissimilarity=name, measure='K2', value=k2[d],
                                 estimable=v[:, d, p, at('K2 estimable')].mean()))
            for m in rb.SIX:
                c = corr(v[:, 2:-1, p, at(m)], v[:, 3:, p, at(m)])
                rows += [dict(base, kind='β with β + 1/2', dissimilarity=f'β = {b:g}', measure=m, value=x) for b, x in zip(tr.BETAS, c)]
                if setting in ('equally full', 'equally full, per β'):
                    c = corr(v[:, :, p, at(m)], v[:, :, tr.PLOTS.index(rb.OWN), at(m)])
                    rows += [dict(base, kind='with microstate entropy', dissimilarity=n, measure=m, value=x) for n, x in zip(tr.dissimilarity_names(), c)]
            for d, name in enumerate(tr.dissimilarity_names()):
                rows.append(dict(base, kind='overlap with the raw Euclidean plot', dissimilarity=name, measure='overlap', value=np.median(v[:, d, p, at('overlap with raw')])))
    return pd.DataFrame(rows)


def surrogate_table():
    rows = []
    z = [pickle.load(open(mw.OUT / 'surrogate_copies' / f'{s[1:]}.pkl', 'rb'))['z'] for s in mw.SYMBOLS]
    for kind in ('shuffled', 'IAAFT'):
        v = np.concatenate([x[kind] for x in z])
        with np.errstate(all='ignore'):
            med, inside = np.nanmedian(v, 0), np.nansum(np.abs(v) < 2, 0) / np.isfinite(v).sum(0)
        for vi, version in enumerate(tr.VERSIONS):
            for m in [*rb.SIX, 'ASYM', 'K2']:
                mi = tr.MEASURES.index(m)
                rows.append(frame(tr.FEW_BETAS, med.shape[1:3]).assign(version=version, copies=kind, measure=m, median_z=med[vi, ..., mi].ravel(), inside=inside[vi, ..., mi].ravel()))
    return pd.concat(rows, ignore_index=True)


def other_settings():
    """The main test and the chosen recurrence rate, with other windows and embeddings."""
    tests, rates = [], []
    for f in sorted((mw.OUT / 'other_settings').glob('*.pkl')):
        d = pickle.load(open(f, 'rb'))
        meta = pd.concat(d['meta'].values(), ignore_index=True)
        values = np.concatenate(list(d['values'].values()))
        full = np.zeros((*values.shape[:2], 2 + len(tr.BETAS), *values.shape[3:]), np.float32)      # same layout as the main run
        full[:, :, [0, 1] + [2 + list(tr.BETAS).index(b) for b in tr.FEW_BETAS]] = values
        tests.append(rb.score(full, meta, {k: rb.RULE_SETS[k] for k in list(rb.RULE_SETS)[:3]}, tr.FEW_BETAS).assign(variant=f.stem))
        pick = np.concatenate(list(d['chosen'].values()))[..., 0].mean(0)
        rates += [dict(variant=f.stem, version=v, dissimilarity=n, rate=pick[vi, i]) for vi, v in enumerate(tr.VERSIONS) for i, n in enumerate(tr.dissimilarity_names(tr.FEW_BETAS))]
    return pd.concat(tests, ignore_index=True), pd.DataFrame(rates)


def simulation_tables():
    sep, rates = [], []
    for f in sorted((mw.OUT / 'simulation_check').glob('*.pkl')):
        d = pickle.load(open(f, 'rb'))
        meta, values = d['meta'], d['values']
        for g in np.unique(meta.regime):
            i = (meta.regime == g).to_numpy()
            pick, med = d['chosen'][i].astype(float), np.median(values[i], 0)
            for vi, version in enumerate(tr.VERSIONS):
                for j, n in enumerate(tr.dissimilarity_names(tr.FEW_BETAS)):
                    row = dict(windows=f.stem, regime=g, version=version, dissimilarity=n, rate=pick[:, vi, j, 0].mean(), entropy=pick[:, vi, j, 1].mean())
                    for rule in rb.RULE_SETS[rb.MAIN][1:]:
                        row |= {f'{m}, {rule[0]}': med[vi, j, tr.PLOTS.index(rule), tr.MEASURES.index(m)] for m in ('DET', 'LAM')}
                    rates.append(row)
        if meta.regime.nunique() == 2:
            sep.append(separation(values, meta.regime.to_numpy(), meta.cluster, tr.FEW_BETAS).assign(windows=f.stem))
    return pd.concat(sep, ignore_index=True), pd.DataFrame(rates)


def save(t, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    t.round(5).to_csv(TABLES / f'{name}.csv.gz', index=False)
    print(name, len(t), flush=True)


def real_tables():
    values, chosen, meta, _ = load_real()
    everything = ('ranking', 'separation', 'value')
    save(pd.concat([rb.score(values, meta, by=everything).assign(indices='all eight'),
                    rb.score(values, meta, by=everything, symbols=NEW_SIX).assign(indices='six new indices'),
                    rb.score(values, meta, betas=np.array([0, .5, 1, 1.5, 2])).assign(indices='all eight, β 0 to 2')]), 'rule_against_beta')
    save(regime_medians(values, meta), 'medians_by_regime')
    save(onset(values, meta), 'around_onsets')
    save(links(values, meta), 'links')


def fullness_table():
    """Added after seeing the main test: fixed recurrence rate against FAN alone, at every fullness."""
    values, _, meta, _ = load_real()
    sets = {x: [(rb.RATE, x), (rb.FAN, x)] for x in ('5%', '10%', '20%', '31%', 'equally full')}
    save(rb.score(values, meta, sets, per_index=False), 'rate_against_fan_by_fullness')


def rate_table():
    _, chosen, meta, _ = load_real()
    save(chosen_rates(chosen, meta), 'chosen_recurrence_rate')


def separation_tables():
    jobs = [(p, v, c) for p in ('all eight', 'six new indices') for v in ('as is', 'level removed')
            for c in ('high vs low volatility', 'jump-heavy vs rest', 'turbulent vs calm periods')]
    with ProcessPoolExecutor(3) as ex:
        save(pd.concat(ex.map(_separation_job, jobs), ignore_index=True), 'separation')


if __name__ == '__main__':
    parts = sys.argv[1:] or ['simulation', 'real', 'fullness', 'rate', 'separation', 'copies', 'other']
    if 'simulation' in parts:
        for t, n in zip(simulation_tables(), ('simulation_separation', 'simulation_rates')):
            save(t, n)
    if 'real' in parts:
        real_tables()
    if 'fullness' in parts:
        fullness_table()
    if 'rate' in parts:
        rate_table()
    if 'separation' in parts:
        separation_tables()
    if 'copies' in parts:
        save(surrogate_table(), 'surrogate_copies')
    if 'other' in parts:
        for t, n in zip(other_settings(), ('other_settings_rule_against_beta', 'other_settings_chosen_rate')):
            save(t, n)
