"""Checks run before any result is read. Run: python -m harrqa.selfcheck <data_dir>"""
import sys
from pathlib import Path

import numpy as np

from rqadesc import geometry as g
from harrqa import data, features as fe, models


def check_plots_match_rqadesc(rng):
    win = np.exp(rng.normal(-9, 0.5, (20, data.W)))
    s = fe.states(win)
    for diss in ('Euclidean (log)', 'β = 1', 'β = 4'):
        d = g.DISS.index(diss)
        D = g.dissimilarity(s, d)
        eps = np.full(len(g.KS), fe.calibrate_eps(win, diss, 6))
        ref = {(ri, li): R for ri, li, R in g.plots(D, eps)}
        li = g.KS.index(6)
        for ri, rule in enumerate(g.RULES):
            R = fe.plot(D, rule, 6, eps[0])
            assert (R == ref[ri, li]).all(), (diss, rule)
            want = g.plot_measures(R, R, R)[:, :len(fe.RQA_NAMES) - 1]     # RR + 8 line measures
            got = fe.measures(R)
            assert np.allclose(got[:, :-1], want), (diss, rule)
            assert np.allclose(got[:, -1], g.plot_measures(R, R, R)[:, 9])  # ASYM
    print('plots and measures match rqadesc: ok')


def check_no_lookahead(panel):
    mkt = data.market(panel.loc['.AEX'])
    k = len(mkt['origins']) // 2
    t = mkt['origins'][k]
    m2 = {**mkt, 'rv': mkt['rv'].copy(), 'bv': mkt['bv'].copy(), 'rsv': mkt['rsv'].copy()}
    for key in ('rv', 'bv', 'rsv'):
        m2[key][t + 1:] *= 3.0                                         # change everything after the origin
    a, b = fe.baselines(mkt), fe.baselines(m2)
    for n in a:
        assert np.allclose(a[n][:k + 1], b[n][:k + 1]), n
    wa, wb = fe.windows(mkt)[:k + 1], fe.windows(m2)[:k + 1]
    assert np.allclose(wa, wb)
    st = dict(diss='Euclidean (log)', rule='FAN', k=6)
    assert np.allclose(fe.rqa_features(wa[-50:], st), fe.rqa_features(wb[-50:], st))
    for h in data.HORIZONS:
        for fit, score in data.schedule(mkt, 'dev', h):
            assert (mkt['origins'][fit] + h <= mkt['origins'][score[0]]).all()
            assert fit.max() < score[0]
    print('no look-ahead in regressors, fit targets realised before scoring: ok')


def check_level_removal_is_a_no_op(panel):
    """Regressing extra regressors on the baseline terms (fit sample only) and using the residuals gives the
    same forecasts as using them raw: both span the same columns."""
    mkt = data.market(panel.loc['.FCHI'])
    X = fe.baselines(mkt)['HAR']
    st = fe.window_stats(fe.windows(mkt))
    y = mkt['targets'][1]
    blocks = data.schedule(mkt, 'dev', 1)
    _, f_raw = models.forecast(X, st, y, blocks)
    out = []
    for fit, score in blocks:
        gam = np.linalg.lstsq(X[fit], st[fit], rcond=None)[0]
        resid = st - X @ gam
        out.append(models.forecast(X, resid, y, [(fit, score)])[1])
    f_res = np.concatenate(out)
    assert np.allclose(f_raw, f_res, rtol=1e-9), np.abs(f_raw / f_res - 1).max()
    print(f'level-removed regressors give identical forecasts (max rel diff {np.abs(f_raw / f_res - 1).max():.1e}): ok')


if __name__ == '__main__':
    panel = data.load(Path(sys.argv[1]), 'dev')
    rng = np.random.default_rng(0)
    check_plots_match_rqadesc(rng)
    check_no_lookahead(panel)
    check_level_removal_is_a_no_op(panel)
