import os
ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
WORK = os.path.join(ROOT, 'work')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
_sys.path.insert(0, HERE)
"""Stage B: uncertainty, the cross->onset relation across moduli, and the censoring location."""
import json, math, random, sys
from collections import defaultdict
sys.path.insert(0, HERE)
import law, analyze
sys.path.insert(0, HERE)
from an_stageB import (load, mean, cell_stats, crossing, onset, onset_lenient, build,
                       spearman, ols, perm_p, Z, OMEGA, OMEGA_CAP, SQFREE, DELTA_CROSS, DELTA_ONSET, TAU)

recs = load(os.path.join(DATA, 'ledger_stageD.jsonl'))
ns = sorted({r['n'] for r in recs if r['op'] == '*'})
groups = {'squarefree omega3': [105, 110, 114, 130, 138],
          'non-square-free': [98, 100, 108, 117, 121, 125, 135],
          'TierB sqfree omega2': [106, 119, 134, 143]}

def cells_from(by, n):
    out = {}
    for dim, d in sorted(by.items()):
        c = cell_stats(d['task'], d['rand'], dim)
        c['dim'] = dim; c['P'] = law.params(dim, n)
        out[dim] = c
    return out

def point(by, n):
    cs = cells_from(by, n)
    cr = crossing(cs); on, why = onset(cs)
    if on is None:
        on, why = onset_lenient(cs)
    return cr, on

bys = {n: build(recs, n) for n in ns}
P = {n: point(bys[n], n) for n in ns}

print('=== seed bootstrap (1000 resamples of the 10 seeds) and leave-one-seed-out, per modulus')
rng = random.Random(7)
boot = {}
for n in ns:
    crs, ons = [], []
    dims = sorted(bys[n])
    for _ in range(1000):
        sub = {}
        for dim in dims:
            d = bys[n][dim]
            ks = sorted(d['task'])
            pick = [rng.choice(ks) for _ in ks]
            sub[dim] = dict(task={i: d['task'][k] for i, k in enumerate(pick)},
                            rand={i: d['rand'][k] for i, k in enumerate(pick) if k in d['rand']})
        cs = cells_from(sub, n)
        c = crossing(cs)
        o, _ = onset(cs)
        if o is None:
            o, _ = onset_lenient(cs)
        if c is not None: crs.append(c)
        if o is not None: ons.append(o)
    loso_c, loso_o = [], []
    for dim_drop in [None]:
        pass
    for k in range(10):
        sub = {}
        for dim in dims:
            d = bys[n][dim]
            ks = [x for x in sorted(d['task']) if x != k]
            sub[dim] = dict(task={i: d['task'][x] for i, x in enumerate(ks)},
                            rand={i: d['rand'][x] for i, x in enumerate(ks) if x in d['rand']})
        cs = cells_from(sub, n)
        c = crossing(cs); o, _ = onset(cs)
        if o is None:
            o, _ = onset_lenient(cs)
        loso_c.append(c); loso_o.append(o)
    q = lambda v: ('%.3f' % v) if v else 'n/a'
    bc = sorted(crs); bo = sorted(ons)
    ci = lambda v: ('%.3f..%.3f' % (v[int(.025 * len(v))], v[int(.975 * len(v)) - 1])) if v else 'n/a'
    lc = [x for x in loso_c if x]; lo = [x for x in loso_o if x]
    boot[n] = dict(cross=P[n][0], onset=P[n][1],
                   cross_ci=ci(bc), onset_ci=ci(bo),
                   cross_loso=('%.3f..%.3f' % (min(lc), max(lc))) if lc else 'n/a',
                   onset_loso=('%.3f..%.3f' % (min(lo), max(lo))) if lo else 'n/a',
                   n_boot_cross=len(crs), n_boot_onset=len(ons))
    print('  n=%-4d cross %s  boot %-15s loso %-15s | onset %s  boot %-15s loso %-15s  (ident %d/%d)'
          % (n, q(P[n][0]), boot[n]['cross_ci'], boot[n]['cross_loso'],
             q(P[n][1]), boot[n]['onset_ci'], boot[n]['onset_loso'],
             len(crs), len(ons)))

print('\n=== does a higher crossover still mean a later onset, across the 16 moduli?')
xs = [P[n][0] for n in ns]; ys = [P[n][1] for n in ns]
rho, p = perm_p(xs, ys)
fit = ols(ys, [[x] for x in xs])
print('  spearman(cross, onset) rho %+.3f  permutation p %.4f' % (rho, p))
print('  OLS onset = %.3f %+.3f * cross   R2 %.2f   (slope t %+.2f)' % (fit['beta'][0], fit['beta'][1], fit['r2'], fit['t'][1]))
offs = [P[n][1] - P[n][0] for n in ns]
print('  onset - cross: median %+.3f  mean %+.3f  SD %.3f  range %+.3f..%+.3f'
      % (sorted(offs)[len(offs) // 2], mean(offs), (sum((o - mean(offs)) ** 2 for o in offs) / (len(offs) - 1)) ** .5, min(offs), max(offs)))
print('  primes multiplication (Stage A measured): -0.351 -0.485 -0.400 -0.377, median -0.389')
print('  does onset-cross correlate with omega/z?', end=' ')
for cov, name in ((OMEGA, 'omega'), (Z, 'z'), (OMEGA_CAP, 'Omega')):
    r2, p2 = perm_p([cov[n] for n in ns], offs)
    print('%s rho %+.3f p %.3f ;' % (name, r2, p2), end=' ')
print()

print('\n=== group means of the residuals')
for g, members in groups.items():
    rc = [P[n][0] - (law.log10_cross_law(n, '*') + DELTA_CROSS) for n in members]
    ro = [P[n][1] - (law.log10_cross_law(n, '*') + DELTA_ONSET) for n in members]
    print('  %-20s n=%d  r_cross mean %+.3f  r_onset mean %+.3f  offset mean %+.3f'
          % (g, len(members), mean(rc), mean(ro), mean([P[n][1] - P[n][0] for n in members])))
print('\n=== residuals vs modulus size (is the break a drift in n?)')
for key, f in (('r_cross', lambda n: P[n][0] - (law.log10_cross_law(n, '*') + DELTA_CROSS)),
               ('r_onset', lambda n: P[n][1] - (law.log10_cross_law(n, '*') + DELTA_ONSET)),
               ('offset', lambda n: P[n][1] - P[n][0])):
    for cov, name in ((ns, 'n'), ([law.log10_cross_law(n, '*') for n in ns], 'L(n)')):
        r3, p3 = perm_p(cov, [f(n) for n in ns])
        print('  %-8s vs %-5s rho %+.3f  p %.4f' % (key, name, r3, p3))

print('\n=== where the censored cells sit relative to the crossing (n=125, n=130)')
for n in (125, 130):
    cs = cells_from(bys[n], n)
    print('  n=%d  measured cross %.3f' % (n, P[n][0]))
    for dim in sorted(cs):
        c = cs[dim]
        y = (math.log10(c['Tmem']) - math.log10(c['Tgen'])) if (c['Tmem'] and c['Tgen']) else None
        mark = '   <-- censored seeds %d/%d' % (c['n_mem'], c['n_rand']) if c['n_mem'] < c['n_rand'] else ''
        print('    d=%-4d log10P %.3f  Tgen %7s(%d)  Tmem %7s(%d)  logTmem-logTgen %s%s'
              % (dim, math.log10(c['P']), 'n/a' if not c['Tgen'] else '%.1f' % c['Tgen'], c['n_gen'],
                 'n/a' if not c['Tmem'] else '%.1f' % c['Tmem'], c['n_mem'],
                 'n/a' if y is None else '%+.3f' % y, mark))

json.dump(boot, open(os.path.join(WORK, 'stageB_boot.json'), 'w'), indent=1)
