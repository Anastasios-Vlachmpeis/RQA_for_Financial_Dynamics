"""Simulation and search tools for choosing beta over a range. Used by beta_range_and_search.ipynb.
Needs only numpy. No real data is read anywhere in this file."""
import numpy as np

W, M = 63, 4                       # days per plot; days per state (m = 4, tau = 1)
N = W - M + 1                      # states per plot
I, J = np.triu_indices(N, M)       # pairs of states that share no day
LO, HI = -3.0, 3.0                 # range that is searched
GRID = np.round(np.arange(LO, HI + .01, .1), 1)
WIDE = np.round(np.r_[np.arange(-6, LO, .5), GRID, np.arange(HI + .5, 6.01, .5)], 1)
STARTS = (-2.5, 0.0, 2.5)
METRICS = ('auc', 'hard', 'soft')

# ---------- simulated volatility ----------
def draw_scenario(k):
    """Scenario k: everything that can change the best beta is drawn at random."""
    r = np.random.default_rng([100, k])
    return dict(k=k, beta=r.uniform(-3, 3), shape=('normal', 'gamma', 'lognormal')[k % 3],
                noise=np.exp(r.uniform(np.log(.15), np.log(.5))),    # largest relative noise at any level
                move=np.exp(r.uniform(np.log(.03), np.log(.3))),     # chance per day that volatility moves
                span=np.exp(r.uniform(np.log(4), np.log(30))))       # highest level / lowest level

def hidden(rng, n, T, move, L=17):
    """Hidden volatility state: stays put, and with chance `move` steps up or down by 1 to 3 of 17 levels."""
    s = np.empty((n, T), int); s[:, 0] = rng.integers(0, L, n)
    for t in range(1, T):
        z = s[:, t-1] + rng.integers(1, 4, n) * rng.choice([-1, 1], n)
        z = np.where(z < 0, -z, z); z = np.where(z > L-1, 2*(L-1) - z, z)
        s[:, t] = np.where(rng.random(n) < move, z, s[:, t-1])
    return s

def add_noise(rng, mu, sc):
    """Mean = level, variance proportional to level**(2 - beta). Three shapes with the same mean and variance."""
    rel = (mu / np.sqrt(sc['span'])) ** (-sc['beta'] / 2)            # relative noise, 1 at the middle level
    rel = rel * sc['noise'] / np.sqrt(sc['span']) ** (abs(sc['beta']) / 2)
    if sc['shape'] == 'gamma': return np.maximum(rng.gamma(1/rel**2, rel**2 * mu), 1e-9 * mu)
    if sc['shape'] == 'lognormal':
        v = np.log1p(rel**2); return mu * np.exp(rng.normal(size=mu.shape) * np.sqrt(v) - v/2)
    x = mu * (1 + rel * rng.normal(size=mu.shape))
    while (x <= 0).any(): b = x <= 0; x[b] = (mu * (1 + rel * rng.normal(size=mu.shape)))[b]
    return x

def simulate(sc, n, T, seed):
    rng = np.random.default_rng([101, sc['k'], seed]); s = hidden(rng, n, T, sc['move'])
    return s, add_noise(rng, sc['span'] ** (s / 16), sc)

def windows(sc, n, seed):
    """n windows with at least 5 same-state and 5 different-state pairs. Returns days and the true pairs."""
    X, Y = [], []; k = 0
    while sum(map(len, X)) < n:
        s, x = simulate(sc, n, W, 1000*seed + k); k += 1
        eq = s[:, :, None] == s[:, None, :]; t = np.ones((n, len(I)), bool)
        for q in range(M): t &= eq[:, I+q, J+q]
        ok = (t.sum(1) >= 5) & ((~t).sum(1) >= 5); X.append(x[ok]); Y.append(t[ok])
    x = np.vstack(X)[:n]; return x / np.median(x, 1, keepdims=True), np.vstack(Y)[:n]

# ---------- beta distance and scores ----------
def pair_distances(x, b):
    """d(state i | state j) and d(state j | state i) for every pair; day distances are added over the 4 days."""
    if abs(b) < 1e-6:
        l = np.log(x); q = x[:, :, None] / x[:, None, :]; D = q - (l[:, :, None] - l[:, None, :]) - 1
    elif abs(b-1) < 1e-6:
        l = np.log(x); D = x[:, :, None]*(l[:, :, None] - l[:, None, :]) - x[:, :, None] + x[:, None, :]
    else:
        p, q = x**b, x**(b-1)
        D = (p[:, :, None] + (b-1)*p[:, None, :] - b*x[:, :, None]*q[:, None, :]) / (b*(b-1))
    S = sum(D[:, k:k+N, k:k+N] for k in range(M))
    return np.maximum(S[:, I, J], 0), np.maximum(S[:, J, I], 0)

def versions(x, t, b):
    u, l = pair_distances(x, b)
    return dict(sym=((u+l)/2, t), asym=(np.hstack([u, l]), np.hstack([t, t])))

def auc(v, t):
    """Chance that a same-state pair is closer than a different-state pair. No threshold needed."""
    o = np.argsort(v, axis=1); tt = np.take_along_axis(t, o, 1); n = t.shape[1]; n1 = t.sum(1)
    return 1 - ((tt * np.arange(1, n+1)).sum(1) - n1*(n1+1)/2) / (n1*(n-n1))

def hard(v, t):
    """Black-and-white plot at a 10% recurrence rate: share of the recurrences that are true."""
    k = round(.1*v.shape[1]); ix = np.argpartition(v, k, 1)[:, :k]
    return np.take_along_axis(t, ix, 1).mean(1)

def soft(v, t, temp=.35):
    """Same score for the grey-scale plot of the learned beta layer (sigmoid of standardised log distance)."""
    l = np.log(v + 1e-12); l = (l - l.mean(1, keepdims=True)) / l.std(1, keepdims=True)
    k = round(.1*v.shape[1]); e = np.partition(l, k, 1)[:, k:k+1]
    g = 1/(1 + np.exp((l-e)/temp)); return (g*t).sum(1) / g.sum(1)

SCORE = dict(auc=auc, hard=hard, soft=soft)

# ---------- searches ----------
class Objective:
    """Average score on a fixed set of windows. Counts how many different beta values were scored."""
    def __init__(s, x, t, ver, metric): s.x, s.t, s.ver, s.metric, s.seen = x, t, ver, metric, {}
    def __call__(s, b):
        b = float(np.clip(b, LO, HI))
        if b not in s.seen: s.seen[b] = SCORE[s.metric](*versions(s.x, s.t, b)[s.ver]).mean()
        return s.seen[b]

def gradient_ascent(f, start, step=1.0, tol=.05, h=.05, maxit=25):
    """Go uphill along the slope. The slope is measured h either side; the step halves when it overshoots."""
    b, last = start, None
    for _ in range(maxit):
        g = f(min(b+h, HI)) - f(max(b-h, LO)); s = np.sign(g)
        if last is not None: step = step/2 if s != last[0] else min(1.0, step*np.clip(g/(last[1]-g+1e-12*s) if s*(last[1]-g) > 0 else 2, .1, 2))
        if step < tol or s == 0: break
        new = np.clip(b + s*step, LO, HI)
        if new == b: break
        last, b = (s, g), new
    return max(f.seen, key=f.seen.get)

def step_halving(f, start, step=1.0, tol=.1):
    """No slope: try one step to each side, move if better, otherwise halve the step."""
    b = start
    while step >= tol:
        c = max((np.clip(b-step, LO, HI), np.clip(b+step, LO, HI)), key=f)
        if f(c) > f(b): b = c
        else: step /= 2
    return b

def bayesian(f, budget=12):
    """As in beta_bayesian_search.ipynb: Gaussian process (Matern 2.5, length 0.4) + expected improvement."""
    from math import erf
    z = lambda b: (np.asarray(b) - LO)/(HI - LO)
    def K(a, b): d = np.sqrt(5)*np.abs(np.subtract.outer(a, b))/.4; return (1 + d + d*d/3)*np.exp(-d)
    tried = [LO, 0.0, HI]
    while len(tried) < budget:
        y = np.array([f(b) for b in tried]); m, s = y.mean(), y.std(); a = z(tried)
        A = np.linalg.inv(K(a, a) + 1e-6*np.eye(len(a))); q = np.setdiff1d(GRID, tried); k = K(z(q), a)
        mu = k @ A @ ((y-m)/s); sd = np.sqrt(np.maximum(1 - np.einsum('ij,jk,ik->i', k, A, k), 1e-15))
        g = mu - ((y-m)/s).max(); u = g/sd; cdf = np.array([.5*(1+erf(v/2**.5)) for v in u])
        tried.append(float(q[np.argmax(g*cdf + sd*np.exp(-u*u/2)/np.sqrt(2*np.pi))]))
    return max(tried, key=f)

# ---------- noise rule (unchanged): beta from the series alone, no labels ----------
def noise_rule(x, nb=8, B=60, seed=0):
    p = 5; g = lambda k: x[:, p+k:x.shape[1]-p+k]; c = g(0); V = lambda h: -(g(h)-c)*(c-g(-h))
    side, v = np.exp(sum(np.log(g(k)) for k in (-4, -3, 3, 4))/4), V(1) - (V(2)-V(1))/3
    def fit(s, c, v):
        b = np.array_split(np.argsort(s), nb); X = np.array([c[k].mean() for k in b]); Y = np.array([v[k].mean() for k in b]); ok = Y > 0
        return np.nan if ok.sum() < .75*nb else 2 - np.polyfit(np.log(X[ok]), np.log(Y[ok]), 1)[0]
    est = fit(side.ravel(), c.ravel(), v.ravel())
    b = np.array_split(np.argsort(side.ravel()), nb)
    carry = np.polyfit([np.log(side.ravel()[k]).mean() for k in b], [np.log(c.ravel()[k].mean()) for k in b], 1)[0]
    n, L = c.shape; q = L//50; S, C, Z = [a[:, :q*50].reshape(n*q, 50) for a in (side, c, v)]; rng = np.random.default_rng(seed)
    bs = [fit(S[i].ravel(), C[i].ravel(), Z[i].ravel()) for i in rng.integers(0, n*q, (B, n*q))]
    se = np.nanstd(bs); return dict(est=est, se=se, carry=carry, declined=bool(not np.isfinite(est) or carry < .85 or se > .5))

# ---------- one full scenario ----------
def extremes(x, b):
    """What the plot looks like at this beta: where recurrences sit, and how full a fixed threshold makes it."""
    u, l = pair_distances(x, b); lev = np.log(sum(x[:, k:k+N] for k in range(M))); r = lev.argsort(1).argsort(1)*3//N
    a, c = np.take_along_axis(r, np.broadcast_to(I, (len(x), len(I))), 1), np.take_along_axis(r, np.broadcast_to(J, (len(x), len(J))), 1)
    o = {}
    for ver, v, p, q in (('sym', (u+l)/2, a, c), ('asym', np.hstack([u, l]), np.hstack([a, c]), np.hstack([c, a]))):
        k = round(.1*v.shape[1]); ix = np.argpartition(v, k, 1)[:, :k]; P, Q = np.take_along_axis(p, ix, 1), np.take_along_axis(q, ix, 1)
        o[ver] = [((P == 0) & (Q == 0)).mean(), ((P == 2) & (Q == 2)).mean(), (v < .1*v.max(1, keepdims=True)).mean(), (v < .05).mean()]
    return o

def run(k, n=250):
    sc = draw_scenario(k); xt, tt = windows(sc, n, 1); xs, ts = windows(sc, n, 2); out = dict(sc=sc, tune={}, score={}, ext={}, search=[])
    for name, x, t, g in (('tune', xt, tt, GRID), ('score', xs, ts, WIDE)):
        A = {(v, m): [] for v in ('sym', 'asym') for m in METRICS}
        for b in g:
            for v, (d, y) in versions(x, t, b).items():
                for m in METRICS: A[v, m].append(SCORE[m](d, y).mean())
        out[name] = {q: np.array(z) for q, z in A.items()}
    e = [extremes(xs[:60], b) for b in WIDE]; out['ext'] = {v: np.array([z[v] for z in e]) for v in ('sym', 'asym')}
    for v in ('sym', 'asym'):
        for meth, m, fn, starts in (('gradient, soft plot', 'soft', gradient_ascent, STARTS), ('step halving, AUC', 'auc', step_halving, STARTS), ('Bayesian, AUC', 'auc', None, (None,))):
            for s in starts:
                f = Objective(xt, tt, v, m); b = bayesian(f) if fn is None else fn(f, s)
                out['search'].append(dict(k=k, version=v, method=meth, metric=m, start=s, beta=float(b), evals=len(f.seen), value=f(b),
                                          tune_auc=Objective(xt, tt, v, 'auc')(b), score_auc=Objective(xs, ts, v, 'auc')(b)))
    out['rule'] = noise_rule(simulate(sc, 8, 1000, 3)[1]); return out
