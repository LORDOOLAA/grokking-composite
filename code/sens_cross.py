import os
ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
WORK = os.path.join(ROOT, 'work')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
_sys.path.insert(0, HERE)
"""Post-hoc sensitivity: a smoother CROSSOVER estimator, compared with the pre-registered one.

Pre-registered crossover = cell means of log10 T_mem (saturated random-label runs) and log10 T_gen
(task runs that reached val 0.99), the gap interpolated linearly in log10 P, root of the first
positive-to-nonpositive sign change.

Smooth crossover = per-seed gap from the matched task and random-label runs at the same (width,
seed), ridge-penalised logistic on the indicator gap > 0 against log10 P, crossing where the fitted
probability is 0.5. Needs work/figdata.json from code/figdata.py.

Prints every number in Table 5 of the paper. Post-hoc: it does not replace the pre-registered
verdicts.
"""
import json, math, statistics as st, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, HERE)
import law

LEDGER = os.path.join(DATA, 'ledger_stageD.jsonl')
LEDGER_A = os.path.join(DATA, 'ledger_stageA.jsonl')
DELTA_CROSS, DELTA_ONSET, TAU = 0.180, -0.209, 0.176
MOD = [98, 100, 105, 106, 108, 110, 114, 117, 119, 121, 125, 130, 134, 135, 138, 143]
PRIMES = [97, 113, 127, 139]


def load(path):
    return [r for r in (json.loads(l) for l in open(path) if l.strip()) if r.get('status') == 'ok']


ok = load(LEDGER)
oka = load(LEDGER_A)
C = json.load(open(os.path.join(WORK, 'figdata.json')))
CO = {int(k): v for k, v in C['composites'].items()}
PR = {int(k): v for k, v in C['primes'].items()}


def seed_pairs(n, src):
    """One record per (width, seed): the per-seed crossover gap and the per-seed delay."""
    by = defaultdict(dict)
    for r in src:
        if r['n'] != n or r['op'] != '*':
            continue
        by[(r['dim'], r['seed'])][r['kind']] = r
    out = []
    for (dim, seed), d in by.items():
        t, rnd = d.get('task'), d.get('rand')
        if t is None:
            continue
        x = math.log10(law.params(dim, n))
        ev = t.get('e_val99')
        ev98, et = t.get('e_val98'), t.get('e_train99')
        delay = None if ev98 is None else (0.0 if et is None else max(0.0, ev98 - et))
        g, cens, unsat = None, False, False
        if ev is None:
            cens = True
        if rnd is not None and rnd.get('saturated') and rnd.get('e_sat'):
            if ev:
                g = math.log10(rnd['e_sat']) - math.log10(ev)
        elif rnd is not None and not rnd.get('saturated'):
            unsat = True
        out.append(dict(x=x, dim=dim, seed=seed, g=g, cens=cens, unsat=unsat, delay=delay))
    return out


def logistic(xs, ys, ridge=1e-3, iters=200):
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    if len(set(y.tolist())) < 2:
        return None
    X = np.column_stack([np.ones_like(x), x - x.mean()])
    w = np.zeros(2)
    for _ in range(iters):
        eta = X @ w
        p = 1 / (1 + np.exp(-eta))
        W = np.clip(p * (1 - p), 1e-6, None)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(2)
        g_ = X.T @ (y - p) - ridge * w
        step = np.linalg.solve(H, g_)
        w = w + step
        if np.max(np.abs(step)) < 1e-10:
            break
    if w[1] == 0:
        return None
    return x.mean() - w[0] / w[1], w


def ols_root(xs, ys):
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    A = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    if beta[1] == 0:
        return None
    return -beta[0] / beta[1]


def cross_estimators(pairs, censored_aware=False):
    xs, ys, gs, gx = [], [], [], []
    for p in pairs:
        y = None
        if p['g'] is not None:
            y = 1.0 if p['g'] > 0 else 0.0
            gs.append(p['g'])
            gx.append(p['x'])
        elif censored_aware:
            if p['cens']:
                y = 0.0
            elif p['unsat']:
                y = 1.0
        if y is not None:
            xs.append(p['x'])
            ys.append(y)
    lg = logistic(xs, ys)
    return (lg[0] if lg else None), ols_root(gx, gs)


def onset_smooth(pairs):
    xs = [p['x'] for p in pairs if p['delay'] is not None]
    ys = [1.0 if p['delay'] > 0 else 0.0 for p in pairs if p['delay'] is not None]
    lg = logistic(xs, ys)
    return lg[0] if lg else None


def boot_cross(pairs, nboot=400, seed=5):
    rng = np.random.RandomState(seed)
    bydim = defaultdict(list)
    for p in pairs:
        bydim[p['dim']].append(p)
    dims = sorted(bydim)
    lg, lo = [], []
    for _ in range(nboot):
        s = []
        for d in dims:
            cell = bydim[d]
            s.extend(cell[i] for i in rng.randint(0, len(cell), len(cell)))
        a, b = cross_estimators(s)
        if a is not None:
            lg.append(a)
        if b is not None:
            lo.append(b)
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (None, None)
    return ci(lg), ci(lo)


def pct_ci(v):
    v = sorted(v)
    return (None, None) if not v else (v[int(.025 * len(v))], v[int(.975 * len(v)) - 1])


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0] * len(v)
    for k, i in enumerate(o):
        r[i] = k + 1
    return np.array(r, float)


def spearman(x, y, nperm=10000, seed=3):
    a, b = rank(x), rank(y)
    rho = float(np.corrcoef(a, b)[0, 1])
    rng = np.random.RandomState(seed)
    cnt = 0
    for _ in range(nperm):
        bb = b.copy()
        rng.shuffle(bb)
        if abs(float(np.corrcoef(a, bb)[0, 1])) >= abs(rho) - 1e-15:
            cnt += 1
    return rho, (cnt + 1) / (nperm + 1)


PAIRS = {n: seed_pairs(n, ok) for n in MOD}
PPAIRS = {n: seed_pairs(n, oka) for n in PRIMES}

print('=== 1. crossing per modulus')
print('   n      L   cross(pre)  r_pre    scross  r_s(0.180)  onset_s  meas_onset')
res = {}
for n in MOD:
    lg, lo = cross_estimators(PAIRS[n])
    on = onset_smooth(PAIRS[n])
    pre = CO[n]['cross']
    res[n] = dict(L=CO[n]['L'], pre=pre, s=lg, lin=lo, onset=on, meas_onset=CO[n]['onset'],
                  r_pre=None if pre is None else pre - (CO[n]['L'] + DELTA_CROSS))
    print('%4d  %.3f  %s  %s   %s  %s  %s  %s' % (
        n, CO[n]['L'], '%.3f' % pre if pre else '  --  ',
        '%+.3f' % res[n]['r_pre'] if res[n]['r_pre'] is not None else '  --  ',
        '%.3f' % lg if lg else '  --  ',
        '%+.3f' % (lg - (CO[n]['L'] + DELTA_CROSS)) if lg else '  --  ',
        '%.3f' % on if on else '  --  ',
        ('%.3f' % CO[n]['onset']) if CO[n]['onset'] is not None else '  n/a '))

print()
print('=== 2. primes: offset delta = cross - L')
pdelta, pdelta_s = [], []
for n in PRIMES:
    lg, lo = cross_estimators(PPAIRS[n])
    pre = PR[n]['cross']
    pdelta.append(pre - PR[n]['L'])
    if lg:
        pdelta_s.append(lg - PR[n]['L'])
    print('  n=%d L %.3f  pre %.3f (d %+.3f)   smooth %s (d %s)' % (
        n, PR[n]['L'], pre, pre - PR[n]['L'],
        '%.3f' % lg if lg else 'undefined', '%+.3f' % (lg - PR[n]['L']) if lg else '--'))
D_SM = st.median(pdelta_s)
print('  median delta: pre %+.3f   smooth %+.3f  spread %s' % (
    st.median(pdelta), D_SM, ['%+.3f' % x for x in pdelta_s]))

print()
print('=== 3. composite crossover residuals')
for n in MOD:
    r = res[n]
    r['r_s'] = None if r['s'] is None else r['s'] - (r['L'] + D_SM)
    r['r_sfix'] = None if r['s'] is None else r['s'] - (r['L'] + DELTA_CROSS)
    print('%4d  r_pre %s   r_smooth %s   r_smooth(0.180) %s' % (
        n, '%+.3f' % r['r_pre'] if r['r_pre'] is not None else '  --  ',
        '%+.3f' % r['r_s'] if r['r_s'] is not None else '  --  ',
        '%+.3f' % r['r_sfix'] if r['r_sfix'] is not None else '  --  '))


def summarise(key, label):
    vals = [(n, res[n][key]) for n in MOD if res[n][key] is not None]
    k = len(vals)
    v = [x[1] for x in vals]
    mean, sd = st.mean(v), st.stdev(v)
    se = sd / math.sqrt(k)
    brk = [n for n, x in vals if abs(x) > TAU]
    print('%-26s n=%2d mean %+.3f  SD %.3f  SE %.3f  %.1f SE from 0  hold %d/%d  breaks %s' % (
        label, k, mean, sd, se, abs(mean) / se, k - len(brk), k, brk))


print()
print('=== 4. summary (tau = %.3f)' % TAU)
summarise('r_pre', 'pre-registered (0.180)')
summarise('r_s', 'smooth, refitted offset')
summarise('r_sfix', 'smooth, offset 0.180')

print()
print('=== 5. bootstrap over seeds')
boots = {n: boot_cross(PAIRS[n]) for n in MOD}
pdraw = [(boot_cross(PPAIRS[n], nboot=400, seed=17)[0], PR[n]['L']) for n in PRIMES]
rng = np.random.RandomState(11)
shift = []
for _ in range(600):
    ds = [rng.uniform(lo_, hi_) - L for (lo_, hi_), L in pdraw if lo_ is not None]
    if not ds:
        continue
    d = st.median(ds)
    rr = [rng.uniform(*boots[n][0]) - (res[n]['L'] + d)
          for n in MOD if res[n]['s'] is not None and boots[n][0][0] is not None]
    if rr:
        shift.append(st.mean(rr))
print('  smooth mean residual bootstrap 95%% CI [%s]' % ', '.join('%+.3f' % x for x in pct_ci(shift)))

print()
print('=== 6. crossing against onset')
for xk, yk, lab in (('pre', 'meas_onset', 'pre-reg cross / pre-reg onset'),
                    ('s', 'onset', 'smooth cross / smooth onset'),
                    ('pre', 'onset', 'pre-reg cross / smooth onset'),
                    ('s', 'meas_onset', 'smooth cross / pre-reg onset')):
    P = [(res[n][xk], res[n][yk]) for n in MOD if res[n][xk] is not None and res[n][yk] is not None]
    a = np.array([p[0] for p in P])
    b = np.array([p[1] for p in P])
    rho, p = spearman(a.tolist(), b.tolist())
    A = np.column_stack([np.ones_like(a), a])
    beta, *_ = np.linalg.lstsq(A, b, rcond=None)
    pred = A @ beta
    r2 = 1 - ((b - pred) ** 2).sum() / ((b - b.mean()) ** 2).sum()
    se = math.sqrt(((b - pred) ** 2).sum() / (len(a) - 2) / ((a - a.mean()) ** 2).sum())
    print('  %-32s spearman %+.3f (p=%.4f)  slope %+.3f (t=%.2f)  R2 %.2f' % (
        lab, rho, p, beta[1], beta[1] / se, r2))

print()
print('=== 7. delay compression under matched estimators')
pon = {n: onset_smooth(PPAIRS[n]) for n in PRIMES}
psc = {n: cross_estimators(PPAIRS[n])[0] for n in PRIMES}
pdl_s = [pon[n] - psc[n] for n in PRIMES if pon[n] and psc[n]]
pdl_pre = [PR[n]['onset'] - PR[n]['cross'] for n in PRIMES]
cdl_s = [res[n]['onset'] - res[n]['s'] for n in MOD if res[n]['onset'] and res[n]['s']]
cdl_pre = [CO[n]['onset'] - CO[n]['cross'] for n in MOD if CO[n]['cross'] and CO[n]['onset'] is not None]
print('  primes: pre-reg median %+.3f   smooth median %+.3f' % (st.median(pdl_pre), st.median(pdl_s)))
print('  comps : pre-reg median %+.3f   smooth median %+.3f' % (st.median(cdl_pre), st.median(cdl_s)))
print('  compression: pre-reg %+.3f   smooth %+.3f' % (
    st.median(cdl_pre) - st.median(pdl_pre), st.median(cdl_s) - st.median(pdl_s)))

print()
print('=== 9. recovered budget at the smooth crossing (same inversion as code/keff.py)')
import keff as _kf
kb, kpre = [], []
for n in MOD:
    if res[n]['s'] is not None:
        kb.append(_kf.k_eff(n, res[n]['s'] - D_SM) / _kf.k_law(n))
    kpre.append(_kf.k_eff(n, res[n]['pre'] - DELTA_CROSS) / _kf.k_law(n))
print('  K_eff/K pre-registered: n=%d mean %.3f range %.2f to %.2f' % (
    len(kpre), st.mean(kpre), min(kpre), max(kpre)))
print('  K_eff/K smooth       : n=%d mean %.3f range %.2f to %.2f' % (
    len(kb), st.mean(kb), min(kb), max(kb)))
print('  smooth onset offset on the primes: %+.3f' % st.median(
    [pon[n] - PR[n]['L'] for n in PRIMES if pon[n]]))
print('  median r_onset - r_cross: pre-reg %+.3f   smooth %+.3f' % (
    st.median([res[n]['meas_onset'] - (res[n]['L'] + DELTA_ONSET)
               - res[n]['r_pre'] for n in MOD if res[n]['meas_onset'] is not None]),
    st.median([res[n]['onset'] - (res[n]['L'] + st.median([pon[m] - PR[m]['L'] for m in PRIMES if pon[m]]))
               - res[n]['r_s'] for n in MOD if res[n]['onset'] is not None and res[n]['r_s'] is not None])))

print()
print('=== 8. estimator disagreement per modulus')
dc = [abs(res[n]['s'] - res[n]['pre']) for n in MOD if res[n]['s'] and res[n]['pre']]
don = [abs(res[n]['onset'] - CO[n]['onset']) for n in MOD if res[n]['onset'] and CO[n]['onset']]
print('  crossing: median |delta| %.3f  max %.3f' % (st.median(dc), max(dc)))
print('  onset:    median |delta| %.3f  max %.3f' % (st.median(don), max(don)))
