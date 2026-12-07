import os
ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
WORK = os.path.join(ROOT, 'work')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
_sys.path.insert(0, HERE)
"""Build the figure data and render F1-F4 for the composite-moduli paper.

Inputs
  /tmp/sa/ledger.jsonl                       Stage A final pack (multiplication, primes)
  /tmp/led/ledger.jsonl                      Stage B complete pack (multiplication, composites)
Outputs
  /tmp/figdata.json                          everything the plots and tables need
  /downloads/paper/fig/f1..f4.{png,pdf}
"""
import json, math, random, statistics as st, sys
from collections import defaultdict
sys.path.insert(0, HERE)
import law, analyze

DELTA_CROSS, DELTA_ONSET, TAU = 0.180, -0.209, 0.176
PRIMES = (97, 113, 127, 139)
Z = {105: .0348, 110: .0293, 114: .0257, 130: .0250, 138: .0213,
     98: .0217, 100: .0328, 108: .0378, 117: .0217, 121: .0069, 125: .0114, 135: .0256,
     106: .0094, 119: .0138, 134: .0075, 143: .0119}
OMEGA = {105: 3, 110: 3, 114: 3, 130: 3, 138: 3, 98: 2, 100: 2, 108: 2, 117: 2,
         121: 1, 125: 1, 135: 2, 106: 2, 119: 2, 134: 2, 143: 2}
OMEGA_CAP = {105: 3, 110: 3, 114: 3, 130: 3, 138: 3, 98: 3, 100: 4, 108: 5, 117: 3,
             121: 2, 125: 3, 135: 4, 106: 2, 119: 2, 134: 2, 143: 2}
SQFREE = {105: 1, 110: 1, 114: 1, 130: 1, 138: 1, 98: 0, 100: 0, 108: 0, 117: 0,
          121: 0, 125: 0, 135: 0, 106: 1, 119: 1, 134: 1, 143: 1}
GROUP = {}
for n in (105, 110, 114, 130, 138): GROUP[n] = 'sqfree3'
for n in (98, 100, 108, 117, 121, 125, 135): GROUP[n] = 'nsf'
for n in (106, 119, 134, 143): GROUP[n] = 'tierB'


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def cell_stats(task, rand):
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
                min_delay=cmin, identified=ident, n_task=len(task), n_rand=len(rand))


def crossing(cs):
    pts = [(math.log10(c['P']), math.log10(c['Tmem']) - math.log10(c['Tgen']))
           for c in cs.values() if c['Tmem'] and c['Tgen']]
    pts.sort()
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 > 0 and y1 <= 0:
            return x0 + (x1 - x0) * y0 / (y0 - y1)
    return None


def onset(cs):
    ds = sorted(cs)
    for i, d in enumerate(ds):
        c = cs[d]
        if c['identified'] and c['min_delay'] and c['min_delay'] > 0:
            if i == 0:
                return None
            if all(cs[e]['identified'] and cs[e]['min_delay'] == 0 for e in ds[:i]):
                return math.log10(c['P'])
            return None
    return None


def by_modulus(recs, ns):
    out = {}
    for n in ns:
        by = defaultdict(lambda: dict(task={}, rand={}))
        for r in recs:
            if r['n'] == n and r['op'] == '*':
                by[r['dim']][r['kind']][r['seed']] = r
        out[n] = by
    return out


def cells_from(by, n):
    out = {}
    for dim, d in sorted(by.items()):
        c = cell_stats(d['task'], d['rand'])
        c['dim'] = dim
        c['P'] = law.params(dim, n)
        out[dim] = c
    return out


def bootstrap(by, n, k=1000, seed=11):
    rng = random.Random(seed)
    dims = sorted(by)
    crs, ons = [], []
    for _ in range(k):
        sub = {}
        for dim in dims:
            d = by[dim]
            ks = sorted(d['task'])
            pick = [rng.choice(ks) for _ in ks]
            sub[dim] = dict(task={i: d['task'][x] for i, x in enumerate(pick)},
                            rand={i: d['rand'][x] for i, x in enumerate(pick) if x in d['rand']})
        cs = cells_from(sub, n)
        c, o = crossing(cs), onset(cs)
        if c is not None: crs.append(c)
        if o is not None: ons.append(o)
    ci = lambda v: (sorted(v)[int(.025 * len(v))], sorted(v)[int(.975 * len(v)) - 1]) if v else (None, None)
    return dict(cross_ci=ci(crs), onset_ci=ci(ons), n_cross=len(crs), n_onset=len(ons))


def main():
    primes = analyze.load(os.path.join(DATA, 'ledger_stageA.jsonl'))
    comps = analyze.load(os.path.join(DATA, 'ledger_stageB.jsonl'))
    data = {'primes': {}, 'composites': {}}
    for label, recs, ns, store in (('primes', primes, PRIMES, data['primes']),
                                   ('composites', comps, sorted({r['n'] for r in comps if r['op'] == '*'}),
                                    data['composites'])):
        bys = by_modulus(recs, ns)
        for n in ns:
            cs = cells_from(bys[n], n)
            cr, on = crossing(cs), onset(cs)
            bs = bootstrap(bys[n], n)
            L = law.log10_cross_law(n, '*')
            store[n] = dict(n=n, L=L, cross=cr, onset=on,
                            pcross=L + DELTA_CROSS, ponset=L + DELTA_ONSET,
                            cross_ci=bs['cross_ci'], onset_ci=bs['onset_ci'],
                            n_cross_boot=bs['n_cross'], n_onset_boot=bs['n_onset'],
                            omega=OMEGA.get(n), Omega=OMEGA_CAP.get(n), z=Z.get(n),
                            sqfree=SQFREE.get(n), group=GROUP.get(n),
                            cells=[dict(dim=c['dim'], log10P=math.log10(c['P']), Tgen=c['Tgen'],
                                        Tmem=c['Tmem'], n_gen=c['n_gen'], n_mem=c['n_mem'],
                                        min_delay=c['min_delay'], identified=c['identified'])
                                   for c in cs.values()])
            r = store[n]
            r['r_cross'] = None if cr is None else cr - r['pcross']
            r['r_onset'] = None if on is None else on - r['ponset']
            r['delay'] = None if (cr is None or on is None) else on - cr
            print('%-4d L %.3f cross %s (%s) onset %s (%s) r %s %s delay %s' % (
                n, L, '%.3f' % cr if cr else 'n/a', '%.3f..%.3f' % bs['cross_ci'] if bs['cross_ci'][0] else 'n/a',
                '%.3f' % on if on else 'n/a', '%.3f..%.3f' % bs['onset_ci'] if bs['onset_ci'][0] else 'n/a',
                '%.3f' % r['r_cross'] if r['r_cross'] is not None else 'n/a',
                '%.3f' % r['r_onset'] if r['r_onset'] is not None else 'n/a',
                '%.3f' % r['delay'] if r['delay'] is not None else 'n/a'))
    json.dump(data, open(os.path.join(WORK, 'figdata.json'), 'w'), indent=1)
    print('\nwrote /tmp/figdata.json')


if __name__ == '__main__':
    main()
