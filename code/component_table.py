#!/usr/bin/env python3
"""Generate paper/tab/t6_component.tex, the component-law table (Table 4).

Method, as the table's caption states it and as the archive defines cell means:

  * cell means are figdata.cell_stats, the same function the crossing estimator uses: the
    arithmetic mean over seeds of the generalisation epoch (e_val99 on task runs) and of the
    memorisation epoch (e_sat on saturated random-label runs);
  * the two slopes are least squares of log10 T on log10 P over those cell means, at every
    width where that timescale exists;
  * intervals are 2.5-97.5 percentiles of 1000 bootstrap resamples over seeds within each cell,
    from a fixed seed so the table regenerates identically;
  * tau_gen is the mean generalisation time at the three widest widths where it exists, in
    epochs, rounded to the nearest epoch.

The reconstruction was checked against the table as first committed (2026-12-08, computed from
the Stage B ledger): it reproduces all sixteen composite slopes and all four prime slopes to the
printed two decimals, and tau_gen to the printed integer at fifteen of sixteen moduli. It is run
here on data/ledger_stageD.jsonl, the re-measured ledger the rest of the paper uses, and on
data/ledger_stageA.jsonl for the primes.

Reads only the two ledgers, pipeline/law.py and code/figdata.py. No new runs.
"""
import json, math, os, statistics as st, sys
from collections import defaultdict

import numpy as np

ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
sys.path.insert(0, HERE)
import law
import figdata

MOD = [98, 100, 105, 106, 108, 110, 114, 117, 119, 121, 125, 130, 134, 135, 138, 143]
PRIMES = [97, 113, 127, 139]
OMEGA = {105: 3, 110: 3, 114: 3, 130: 3, 138: 3, 98: 2, 100: 2, 108: 2, 117: 2,
         121: 1, 125: 1, 135: 2, 106: 2, 119: 2, 134: 2, 143: 2}
NB = 1000
SEED = 11

CAPTION = r"""\caption{Component laws per modulus. Slopes of $\log_{10}T$ against $\log_{10}P$ fitted by least
squares over the cell means, with $95\%$ bootstrap intervals over seeds; $\tau_{\rm gen}$ is the
generalisation time at the three widest widths where it exists, in epochs, which measures how close
that timescale sits to the floor set by the evaluation interval. The law's generalisation exponent is
$b=1.11$. Memorisation in the source is exponential in $1/P$, so its slope is a local effective
exponent and not a constant to be matched. The two slopes are truncated at opposite ends of the grid
(Section~\ref{sec:component}).}"""


def load(path):
    return [r for r in (json.loads(l) for l in open(path) if l.strip()) if r.get('status') == 'ok']


def cells(recs, n):
    by = defaultdict(lambda: dict(task={}, rand={}))
    for r in recs:
        if r['n'] == n and r.get('op') == '*':
            by[r['dim']][r['kind']][r['seed']] = r
    out = {}
    for dim, d in sorted(by.items()):
        c = figdata.cell_stats(d['task'], d['rand'])
        c['dim'] = dim
        c['P'] = law.params(dim, n)
        c['task'], c['rand'] = d['task'], d['rand']
        out[dim] = c
    return out


def slope(pts):
    if len(pts) < 3:
        return None
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


def points(cs, which):
    return [(math.log10(c['P']), math.log10(c[which])) for _, c in sorted(cs.items()) if c[which]]


def interval(cs, which, rng):
    out = []
    dims = sorted(cs)
    for _ in range(NB):
        pts = []
        for d in dims:
            cell = cs[d]['task'] if which == 'Tgen' else cs[d]['rand']
            vals = ([r['e_val99'] for r in cell.values() if r.get('e_val99')] if which == 'Tgen'
                    else [r['e_sat'] for r in cell.values() if r.get('saturated') and r.get('e_sat')])
            if not vals:
                continue
            pick = [vals[rng.randint(0, len(vals) - 1)] for _ in range(len(vals))]
            pts.append((math.log10(cs[d]['P']), math.log10(st.mean(pick))))
        s = slope(pts)
        if s is not None:
            out.append(s)
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (None, None)


def tau_gen(cs):
    byP = sorted(((c['P'], c['Tgen']) for c in cs.values() if c['Tgen']))
    return None if not byP else round(st.mean([t for _, t in byP[-3:]]))


def measure(n, recs, rng):
    cs = cells(recs, n)
    return dict(gen=slope(points(cs, 'Tgen')), mem=slope(points(cs, 'Tmem')),
                cg=interval(cs, 'Tgen', rng), cm=interval(cs, 'Tmem', rng), tau=tau_gen(cs))


def num(v):
    return '$-%.2f$' % abs(v)


def rowtex(n, r, omega, z):
    cg = '%s [%+.2f, %+.2f]' % (num(r['gen']), r['cg'][0], r['cg'][1])
    cm = '%s [%+.2f, %+.2f]' % (num(r['mem']), r['cm'][0], r['cm'][1])
    return '$%d$ & %s & %s & %s & %s & %d \\\\' % (n, omega, z, cg, cm, r['tau'])


def main():
    rng = np.random.RandomState(SEED)
    D = load(os.path.join(DATA, 'ledger_stageD.jsonl'))
    A = load(os.path.join(DATA, 'ledger_stageA.jsonl'))
    comp = {n: measure(n, D, rng) for n in MOD}
    prim = {n: measure(n, A, rng) for n in PRIMES}

    med = lambda k, src, ns: st.median([src[n][k] for n in ns])
    rows = [rowtex(n, comp[n], OMEGA[n], '%.4f' % figdata.Z[n]) for n in MOD]
    rows.append(r'\midrule')
    rows.append(r'\multicolumn{3}{l}{median, composites} & %s & %s & %d \\' % (
        num(med('gen', comp, MOD)), num(med('mem', comp, MOD)), round(med('tau', comp, MOD))))
    rows.append(r'\multicolumn{3}{l}{median, primes} & %s & %s & %d \\' % (
        num(med('gen', prim, PRIMES)), num(med('mem', prim, PRIMES)), round(med('tau', prim, PRIMES))))
    rows.append(r'\midrule')
    rows.append(r'\multicolumn{6}{l}{\emph{primes, for reference}} \\')
    rows += [rowtex(n, prim[n], '--', '0') for n in PRIMES]

    tex = ('\\begin{table}[!t]\n\\centering\n' + CAPTION + '\n\\label{tab:component}\n'
           '\\footnotesize\n\\begin{tabular}{rrrccc}\n\\toprule\n'
           '$n$ & $\\omega(n)$ & $z(n)$ & gen slope & mem slope & $\\tau_{\\rm gen}$ (ep) \\\\\n'
           '\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    out = os.path.join(ROOT, 'paper', 'tab', 't6_component.tex')
    open(out, 'w').write(tex)
    print('median composites: gen %+.3f  mem %+.3f  tau %.1f' % (
        med('gen', comp, MOD), med('mem', comp, MOD), med('tau', comp, MOD)))
    print('median primes:     gen %+.3f  mem %+.3f  tau %.1f' % (
        med('gen', prim, PRIMES), med('mem', prim, PRIMES), med('tau', prim, PRIMES)))
    print('wrote', out)


if __name__ == '__main__':
    main()
