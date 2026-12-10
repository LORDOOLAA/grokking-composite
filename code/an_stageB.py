import os
ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
WORK = os.path.join(ROOT, 'work')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
_sys.path.insert(0, HERE)
"""Stage B verdict: apply predictions.md section 5 to the complete composite ledger.

Estimators are copied verbatim in logic from analyze.py (cells / crossing / onset),
re-expressed over a per-seed dict so seeds can be resampled cheaply. The point
estimates are cross-checked against analyze.py's own output for all 16 moduli.
"""
import json, math, random, sys
from collections import defaultdict
sys.path.insert(0, HERE)
import law, analyze

LEDGER = os.path.join(DATA, 'ledger_stageD.jsonl')
DELTA_CROSS, DELTA_ONSET = 0.180, -0.209
TAU = 0.176
Z = {105: .0348, 110: .0293, 114: .0257, 130: .0250, 138: .0213,
     98: .0217, 100: .0328, 108: .0378, 117: .0217, 121: .0069, 125: .0114, 135: .0256,
     106: .0094, 119: .0138, 134: .0075, 143: .0119}
OMEGA = {105: 3, 110: 3, 114: 3, 130: 3, 138: 3, 98: 2, 100: 2, 108: 2, 117: 2,
         121: 1, 125: 1, 135: 2, 106: 2, 119: 2, 134: 2, 143: 2}
OMEGA_CAP = {105: 3, 110: 3, 114: 3, 130: 3, 138: 3, 98: 3, 100: 4, 108: 5, 117: 3,
             121: 2, 125: 3, 135: 4, 106: 2, 119: 2, 134: 2, 143: 2}
SQFREE = {105: 1, 110: 1, 114: 1, 130: 1, 138: 1, 98: 0, 100: 0, 108: 0, 117: 0,
          121: 0, 125: 0, 135: 0, 106: 1, 119: 1, 134: 1, 143: 1}


def load(path):
    recs = {}
    for line in open(path, encoding='utf-8'):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get('status') == 'ok':
            recs[r['run_id']] = r
    return list(recs.values())


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def cell_stats(task, rand, n):
    """One cell from its per-seed rows. Same rules as analyze.cells."""
    gen = [r['e_val99'] for r in task.values() if r.get('e_val99')]
    mem = [r['e_sat'] for r in rand.values() if r.get('saturated') and r.get('e_sat')]
    delays, unres, zeros = [], 0, 0
    for r in task.values():
        ev, et = r.get('e_val98'), r.get('e_train99')
        if ev is None:
            unres += 1
        elif et is None:
            zeros += 1
        else:
            dl = max(0, ev - et)
            if dl == 0:
                zeros += 1
            delays.append(dl)
    pos = [x for x in delays if x > 0]
    if zeros or any(x == 0 for x in delays):
        cmin, ident = 0, True
    elif task and unres == 0 and pos:
        cmin, ident = min(pos), True
    else:
        cmin, ident = None, False
    return dict(Tgen=mean(gen), n_gen=len(gen), Tmem=mean(mem), n_mem=len(mem),
                min_delay=cmin, identified=ident, unresolved=unres,
                n_task=len(task), n_rand=len(rand))


def crossing(cs):
    pts = [(math.log10(c['P']), math.log10(c['Tmem']) - math.log10(c['Tgen']))
           for c in cs.values() if c['Tmem'] and c['Tgen']]
    pts.sort()
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 > 0 and y1 <= 0:
            return x0 + (x1 - x0) * y0 / (y0 - y1)
    return None


def crossing_min(cs, k=8):
    sub = {d: c for d, c in cs.items() if c['n_gen'] >= k and c['n_mem'] >= k}
    return crossing(sub)


def onset(cs):
    ds = sorted(cs)
    for i, d in enumerate(ds):
        c = cs[d]
        if c['identified'] and c['min_delay'] and c['min_delay'] > 0:
            if i == 0:
                return None, 'left-censored'
            if all(cs[e]['identified'] and cs[e]['min_delay'] == 0 for e in ds[:i]):
                return math.log10(c['P']), 'ok'
            return None, 'unresolved (a smaller width is not zero-delay)'
    return None, 'no positive identified minimum'


def onset_lenient(cs):
    ds = sorted(cs)
    fz = next((i for i, d in enumerate(ds) if cs[d]['identified'] and cs[d]['min_delay'] == 0), None)
    if fz is None:
        return None, 'no zero-delay cell'
    sub = {d: cs[d] for d in ds[fz:]}
    ss = sorted(sub)
    for i, d in enumerate(ss):
        c = sub[d]
        if c['identified'] and c['min_delay'] and c['min_delay'] > 0:
            if all(sub[e]['identified'] and sub[e]['min_delay'] == 0 for e in ss[:i]):
                return math.log10(c['P']), 'ok (lenient)'
            return None, 'unresolved even leniently'
    return None, 'no positive identified minimum'


def build(recs, n):
    by = defaultdict(lambda: dict(task={}, rand={}))
    for r in recs:
        if r['n'] == n and r['op'] == '*':
            by[r['dim']][r['kind']][r['seed']] = r
    return by


def cells_from(by):
    out = {}
    for dim, d in sorted(by.items()):
        c = cell_stats(d['task'], d['rand'], dim)
        c['dim'] = dim
        c['P'] = law.params(dim, next(iter(by[dim]['task'].values()), {'n': 0})['n'] or 0) if False else law.params(dim, CUR_N)
        out[dim] = c
    return out


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = mean(rx), mean(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else None


def ols(y, X):
    """Least squares with intercept; returns coefs, se, t, r2."""
    k = len(X[0]) + 1
    rows = [[1.0] + list(x) for x in X]
    XtX = [[sum(rows[i][a] * rows[i][b] for i in range(len(rows))) for b in range(k)] for a in range(k)]
    Xty = [sum(rows[i][a] * y[i] for i in range(len(rows))) for a in range(k)]
    # gaussian elimination with inverse
    M = [XtX[i][:] + [1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            return None
        d = M[col][col]
        M[col] = [v / d for v in M[col]]
        for r in range(k):
            if r != col and abs(M[r][col]) > 0:
                f = M[r][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    inv = [row[k:] for row in M]
    beta = [sum(inv[a][b] * Xty[b] for b in range(k)) for a in range(k)]
    yhat = [sum(rows[i][a] * beta[a] for a in range(k)) for i in range(len(rows))]
    resid = [y[i] - yhat[i] for i in range(len(y))]
    dof = len(y) - k
    s2 = sum(e * e for e in resid) / dof if dof > 0 else float('nan')
    se = [math.sqrt(max(0.0, s2 * inv[a][a])) for a in range(k)]
    ybar = mean(y)
    sst = sum((v - ybar) ** 2 for v in y)
    sse = sum(e * e for e in resid)
    r2 = 1 - sse / sst if sst else None
    return dict(beta=beta, se=se, t=[beta[a] / se[a] if se[a] else None for a in range(k)],
                r2=r2, dof=dof, s2=s2)


def perm_p(x, y, nperm=10000, seed=12345):
    rho = spearman(x, y)
    rng = random.Random(seed)
    y2 = list(y)
    cnt = 0
    for _ in range(nperm):
        rng.shuffle(y2)
        r = spearman(x, y2)
        if r is not None and abs(r) >= abs(rho) - 1e-12:
            cnt += 1
    return rho, (cnt + 1) / (nperm + 1)


def main():
    global CUR_N
    recs = load(LEDGER)
    ns = sorted({r['n'] for r in recs if r['op'] == '*'})
    print('ok rows %d   moduli %d   n = %s' % (len(recs), len(ns), ns))

    # cross-check my cell_stats against analyze.py's cells()
    mism = 0
    for n in ns:
        mine = cells_from(build(recs, n)) if False else None
    rows = []
    for n in ns:
        CUR_N = n
        by = build(recs, n)
        cs = cells_from(by)
        ref = analyze.cells(recs, n, '*')
        for d in ref:
            a, b = cs[d], ref[d]
            if (a['identified'] != b['identified'] or a['min_delay'] != b['min_delay']
                    or (a['Tgen'] or 0) != (b['Tgen'] or 0) or (a['Tmem'] or 0) != (b['Tmem'] or 0)):
                mism += 1
                print('  MISMATCH n=%d d=%d %s vs %s' % (n, d, a, b))
        cr = crossing(cs); cr8 = crossing_min(cs)
        on, why = onset(cs)
        lon, lwhy = onset_lenient(cs)
        L = law.log10_cross_law(n, '*')
        rows.append(dict(n=n, L=L, cross=cr, cross8=cr8, onset=on, why=why, lon=lon, lwhy=lwhy,
                         pcross=L + DELTA_CROSS, ponset=L + DELTA_ONSET,
                         n_mem_cells=sum(1 for c in cs.values() if 0 < c['n_mem'] < c['n_rand']),
                         n_gen_cells=sum(1 for c in cs.values() if 0 < c['n_gen'] < c['n_task']),
                         cells=cs))
    print('cell-level cross-check mismatches vs analyze.py: %d' % mism)

    hdr = ('  n   omega  z      L(n)  cross   onset  onset_l  |  r_cross  r_onset   cross-L  onset-L')
    print('\n' + hdr)
    for r in rows:
        rc = None if r['cross'] is None else r['cross'] - r['pcross']
        ro_src = r['onset'] if r['onset'] is not None else r['lon']
        ro = None if ro_src is None else ro_src - r['ponset']
        r['r_cross'], r['r_onset'], r['onset_used'] = rc, ro, ro_src
        print('%4d  %3d  %.4f  %.3f  %s  %s  %s  |  %s  %s   %+.3f  %+.3f' % (
            r['n'], OMEGA[r['n']], Z[r['n']], r['L'],
            '  -  ' if r['cross'] is None else '%.3f' % r['cross'],
            '  -  ' if r['onset'] is None else '%.3f' % r['onset'],
            '  -  ' if r['lon'] is None else '%.3f' % r['lon'],
            '   -  ' if rc is None else '%+.3f' % rc,
            '   -  ' if ro is None else '%+.3f' % ro,
            r['cross'] - r['L'] if r['cross'] else float('nan'),
            (ro_src - r['L']) if ro_src else float('nan')))

    print('\nnot identified: crossover %s' % [r['n'] for r in rows if r['cross'] is None])
    print('               onset strict %s' % [(r['n'], r['why']) for r in rows if r['onset'] is None])
    print('               onset lenient %s' % [(r['n'], r['lwhy']) for r in rows if r['lon'] is None])
    print('cells with censored seeds (0 < obs < planned): mem %d cells, gen %d cells' % (
        sum(r['n_mem_cells'] for r in rows), sum(r['n_gen_cells'] for r in rows)))

    for key, label in (('r_cross', 'CROSSOVER'), ('r_onset', 'ONSET')):
        vals = [r for r in rows if r[key] is not None]
        print('\n=== %s residuals (measured - predicted), tau = %.3f' % (label, TAU))
        holds = [r['n'] for r in vals if abs(r[key]) <= TAU]
        breaks = [r['n'] for r in vals if abs(r[key]) > TAU]
        print('  n identified %d   holds %d %s   breaks %d %s' % (len(vals), len(holds), holds, len(breaks), breaks))
        print('  median residual %+.3f   mean %+.3f   SD %.3f   min %+.3f   max %+.3f' % (
            sorted(r[key] for r in vals)[len(vals) // 2], mean([r[key] for r in vals]),
            (sum((r[key] - mean([x[key] for x in vals])) ** 2 for r in vals) / (len(vals) - 1)) ** 0.5,
            min(r[key] for r in vals), max(r[key] for r in vals)))
        if len(vals) >= 5:
            for cov, name in ((OMEGA, 'omega'), (Z, 'z'), (OMEGA_CAP, 'Omega'), (SQFREE, 'sqfree')):
                rho, p = perm_p([cov[r['n']] for r in vals], [r[key] for r in vals])
                print('  spearman %-7s rho %+.3f   permutation p %.4f' % (name, rho, p))
            for cols, name in (((OMEGA, Z), 'omega + z'), ((OMEGA, Z, SQFREE), 'omega + z + sqfree')):
                fit = ols([r[key] for r in vals], [[c[r['n']] for c in cols] for r in vals])
                if fit:
                    print('  OLS %-20s R2 %s  coefs %s  t %s' % (
                        name, 'n/a' if fit['r2'] is None else '%.2f' % fit['r2'],
                        ' '.join('%+.3f' % b for b in fit['beta']),
                        ' '.join('n/a' if t is None else '%+.2f' % t for t in fit['t'])))

    print('\n=== onset minus crossover, per modulus (paper: primes division -0.170, primes multiplication -0.394)')
    off = [(r['n'], r['onset_used'] - r['cross']) for r in rows if r['cross'] is not None and r['onset_used'] is not None]
    for n, v in off:
        print('   n=%-4d %+.3f' % (n, v))
    if off:
        print('   median %+.3f  (n=%d)' % (sorted(v for _, v in off)[len(off) // 2], len(off)))

    print('\n=== min-8-of-10-seeds crossover sensitivity')
    for r in rows:
        if r['cross'] is not None and r['cross8'] is not None:
            d = r['cross8'] - r['cross']
            print('   n=%-4d cross %.3f  min8 %.3f  shift %+.3f %s' % (r['n'], r['cross'], r['cross8'], d, 'FLAG' if abs(d) > 0.05 else ''))

    json.dump([{k: v for k, v in r.items() if k != 'cells'} for r in rows], open(os.path.join(WORK, 'stageB_rows.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
