import os
ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
WORK = os.path.join(ROOT, 'work')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
_sys.path.insert(0, HERE)
"""Post-hoc sensitivity: a smoother onset estimator, compared with the pre-registered one.

Pre-registered onset = first width where every seed has a positive delay and every smaller
width has a zero-delay seed (analyze.onset). Sensitivity = where the fitted probability of a
positive per-seed delay crosses 0.5, from a ridge-penalised logistic in log10 P.
"""
import json, math, statistics as st, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, HERE)
import law

LEDGER = os.path.join(DATA, 'ledger_stageD.jsonl')
DELTA_ONSET, DELTA_CROSS, TAU = -0.209, 0.180, 0.176
MOD = [98, 100, 105, 106, 108, 110, 114, 117, 119, 121, 125, 130, 134, 135, 138, 143]
PRIMES = [97, 113, 127, 139]

rows = [json.loads(l) for l in open(LEDGER) if l.strip()]
ok = [r for r in rows if r.get('status') == 'ok']
pa = [json.loads(l) for l in open(os.path.join(DATA, 'ledger_stageA.jsonl')) if l.strip()]
oka = [r for r in pa if r.get('status') == 'ok']
C = json.load(open(os.path.join(WORK, 'figdata.json')))
CO = {int(k): v for k, v in C['composites'].items()}
PR = {int(k): v for k, v in C['primes'].items()}


def seed_rows(n, op='*', src=None):
    """per-seed (log10P, delay, has_delay, dim) for task runs, delay = e_val98 - e_train99."""
    out = []
    for r in (src if src is not None else ok):
        if r['n'] != n or r['kind'] != 'task':
            continue
        ev, et = r.get('e_val98'), r.get('e_train99')
        if ev is None:
            continue                      # censored: val never reached 0.98
        if et is None:
            d = 0.0                       # val before train: zero delay
        else:
            d = max(0.0, ev - et)
        out.append((math.log10(law.params(r['dim'], n)), d, 1.0 if d > 0 else 0.0, r['dim']))
    out.sort()
    return out


def logistic_cross(pts, ridge=1e-3, iters=200):
    x = np.array([p[0] for p in pts])
    y = np.array([p[2] for p in pts])
    X = np.column_stack([np.ones_like(x), x - x.mean()])
    w = np.zeros(2)
    for _ in range(iters):
        eta = X @ w
        p = 1 / (1 + np.exp(-eta))
        W = np.clip(p * (1 - p), 1e-6, None)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(2)
        g = X.T @ (y - p) - ridge * w
        step = np.linalg.solve(H, g)
        w = w + step
        if np.max(np.abs(step)) < 1e-10:
            break
    xm = x.mean()
    if w[1] == 0:
        return None, None
    xstar = xm - w[0] / w[1]
    return xstar, w


def linear_cross(pts):
    x = np.array([p[0] for p in pts])
    d = np.array([p[1] for p in pts])
    A = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(A, d, rcond=None)
    if beta[1] <= 0:
        return None
    return -beta[0] / beta[1]


def ols_onset_boot(pts, nboot=1000, seed=7):
    """bootstrap over seeds: resample seeds within each cell, refit the logistic."""
    rng = np.random.RandomState(seed)
    bydim = defaultdict(list)
    for p in pts:
        bydim[p[3]].append(p)
    dims = sorted(bydim)
    out = []
    for _ in range(nboot):
        sample = []
        for dm in dims:
            cell = bydim[dm]
            idx = rng.randint(0, len(cell), len(cell))
            sample.extend(cell[i] for i in idx)
        xs, _ = logistic_cross(sample)
        if xs is not None:
            out.append(xs)
    return (np.percentile(out, 2.5), np.percentile(out, 97.5)) if out else (None, None)


print('n    measured  logit   delta   cross   ons>cross?  frac_pos@onset  frac_pos@onset+1  lin')
res = {}
for n in MOD:
    pts = seed_rows(n)
    xs, w = logistic_cross(pts)
    lin = linear_cross(pts)
    meas = CO[n]['onset']
    cross = CO[n]['cross']
    bydim = defaultdict(list)
    for p in pts:
        bydim[p[3]].append(p[2])
    dims = sorted(bydim)
    # the measured onset cell and the one above it
    Lm = (min(dims, key=lambda d: abs(math.log10(law.params(d, n)) - meas))
          if meas is not None else None)
    up = [d for d in dims if d > Lm] if Lm is not None else []
    f0 = np.mean(bydim[Lm]) if bydim.get(Lm) else float('nan')
    f1 = np.mean(bydim[up[0]]) if up else float('nan')
    lo, hi = ols_onset_boot(pts)
    res[n] = dict(meas=meas, logit=xs, lin=lin, ci=(lo, hi), cross=cross, f0=f0, f1=f1,
                   slope=float(w[1]) if xs is not None else None)
    print('%3d  %-6s   %s  %s  %.3f   %-10s  %.1f            %.1f              %s' % (
        n, ('%.3f' % meas) if meas is not None else 'n/a',
        ('%.3f' % xs) if xs else '  --  ',
        ('%+.3f' % (xs - meas)) if (xs and meas is not None) else '  --  ',
        cross, 'YES' if (xs and xs > cross) else 'no',
        f0, f1, ('%.3f' % lin) if lin else '--'))

print()
print('=== residuals under each estimator (L+delta_onset, delta=-0.209)')
rows_out = []
for n in MOD:
    r = res[n]
    L = CO[n]['L']
    pred = L + DELTA_ONSET
    rm = (r['meas'] - pred) if r['meas'] is not None else None
    rl = (r['logit'] - pred) if r['logit'] else None
    rows_out.append((n, rm, rl, r['logit'], r['cross'], r['meas']))
    print('%3d  meas r=%s   logit r=%s   L=%.3f pred=%.3f' % (
        n, ('%+.3f' % rm) if rm is not None else '  n/a  ',
        ('%+.3f' % rl) if rl is not None else '  --  ', L, pred))

for lab, idx in (('pre-registered', 1), ('logistic (post-hoc)', 2)):
    vals = [x[idx] for x in rows_out if x[idx] is not None]
    k = len(vals)
    mean = st.mean(vals)
    sd = st.stdev(vals)
    se = sd / math.sqrt(k)
    brk = [x[0] for x in rows_out if x[idx] is not None and abs(x[idx]) > TAU]
    print('%-20s n=%d mean %+.3f SD %.3f SE %.3f  %.1f SE from 0  breaks %d: %s' % (
        lab, k, mean, sd, se, abs(mean) / se, len(brk), brk))
    dl = [(x[5] if idx == 1 else x[3]) - x[4] for x in rows_out
          if (x[idx] is not None and (x[5] if idx == 1 else x[3]) is not None)]
    print('    delay (onset - cross): median %+.3f mean %+.3f' % (st.median(dl), st.mean(dl)))

print()
print('=== the two moduli whose onset sits above their own crossover')
for n in MOD:
    r = res[n]
    if r['meas'] is None or r['meas'] <= r['cross']:
        continue
    print('n=%d measured onset %.3f  logistic onset %s  crossover %.3f  onset-cross: meas %+.3f, logit %s' % (
        n, r['meas'], ('%.3f' % r['logit']) if r['logit'] else '--', r['cross'],
        r['meas'] - r['cross'], ('%+.3f' % (r['logit'] - r['cross'])) if r['logit'] else '--'))

print()
print('=== non-monotonicity at the measured onset cell')
bad = [(n, res[n]['f0'], res[n]['f1']) for n in MOD if res[n]['f1'] < 1.0]
print('moduli where the width above the measured onset still has a zero-delay seed: %d' % len(bad))
for n, f0, f1 in bad:
    print('  n=%3d  frac positive at onset %.1f, at next width %.1f' % (n, f0, f1))

print()
print('=== primes under the same estimator (Stage A ledger)')
psens = {}
for n in PRIMES:
    pts = seed_rows(n, src=oka)
    xs, w = logistic_cross(pts)
    psens[n] = xs
    print('n=%d cells=%d seeds=%d  measured %.3f  logistic %s  cross %.3f  delay meas %+.3f  delay logit %s' % (
        n, len({p[3] for p in pts}), len(pts), PR[n]['onset'],
        ('%.3f' % xs) if xs else 'undefined', PR[n]['cross'],
        PR[n]['onset'] - PR[n]['cross'],
        ('%+.3f' % (xs - PR[n]['cross'])) if xs else '--'))

ds = [psens[n] - PR[n]['L'] for n in PRIMES if psens[n] is not None]
if ds:
    d_smooth = st.median(ds)
    print('delta_onset smooth on primes = %+.3f (pre-registered %+.3f), spread %s' % (
        d_smooth, DELTA_ONSET, ['%+.3f' % x for x in ds]))
    print()
    print('=== composites: smooth onset against a smooth-calibrated offset')
    vals, brk, delays = [], [], []
    for n in MOD:
        x = res[n]['logit']
        if x is None:
            continue
        r = x - (CO[n]['L'] + d_smooth)
        vals.append(r)
        delays.append(x - CO[n]['cross'])
        if abs(r) > TAU:
            brk.append(n)
        print('  n=%3d smooth onset %.3f  pred %.3f  r=%+.3f %s' % (
            n, x, CO[n]['L'] + d_smooth, r, 'BREAK' if abs(r) > TAU else 'hold'))
        _dims = sorted(math.log10(law.params(d, n)) for d in {p[3] for p in seed_rows(n)})
        print('     off-grid: %s   ci %s   r_first %s   cross %.3f   shift %s' % (
            'YES' if (x < min(_dims) or x > max(_dims)) else 'no',
            '[%.3f, %.3f]' % res[n]['ci'] if res[n]['ci'][0] is not None else 'n/a',
            ('%+.3f' % (res[n]['meas'] - (CO[n]['L'] + DELTA_ONSET))) if res[n]['meas'] is not None else 'n/a',
            CO[n]['cross'],
            ('%+.3f' % (x - res[n]['meas'])) if res[n]['meas'] is not None else 'n/a'))
    k = len(vals)
    mean, sd = st.mean(vals), st.stdev(vals)
    se = sd / math.sqrt(k)
    print('smooth-calibrated: n=%d mean %+.3f SD %.3f SE %.3f  %.1f SE from 0  breaks %d: %s' % (
        k, mean, sd, se, abs(mean) / se, len(brk), brk))
    print('delay (onset-cross) smooth: median %+.3f  vs pre-registered %+.3f' % (
        st.median(delays), st.median([CO[n]['onset'] - CO[n]['cross'] for n in MOD if CO[n]['onset'] is not None])))
json.dump({str(k): {kk: (vv if not isinstance(vv, tuple) else list(vv)) for kk, vv in v.items()}
           for k, v in res.items()}, open(os.path.join(WORK, 'sens.json'), 'w'), indent=1)
print('\nwrote', os.path.join(WORK,'sens.json'))


# --- write paper/tab/t4.tex (Table 7): onset under the two estimators, per modulus ---
if ds:
    _rows, _dag = [], []
    for n in MOD:
        x, meas = res[n]['logit'], res[n]['meas']
        _dims = sorted(math.log10(law.params(d, n)) for d in {p[3] for p in seed_rows(n)})
        off = x is not None and (x < min(_dims) or x > max(_dims))
        deg = x is not None and (x < min(_dims) - 0.5 or x > max(_dims) + 0.5)
        if off:
            _dag.append(n)
        if deg:
            on_s, ci_s = 'degenerate', ''
        else:
            on_s = '%.3f' % x
            ci_s = ' [%.3f, %.3f]' % res[n]['ci']
        shift = ('%+.3f' % (x - meas)) if (x is not None and meas is not None) else '--'
        rf = ('%+.3f' % (meas - (CO[n]['L'] + DELTA_ONSET))) if meas is not None else '--'
        rs = ('%+.3f' % (x - (CO[n]['L'] + d_smooth))) if x is not None else '--'
        call = ('\\textbf{break}' if abs(x - (CO[n]['L'] + d_smooth)) > TAU else 'hold') if x is not None else '--'
        _rows.append('%s & %s & %s%s & %s & %s & %s & %s \\\\' % (
            ('%d$^{\\dagger}$' % n) if off else '$%d$' % n,
            'not identified' if meas is None else '%.3f' % meas,
            on_s, ci_s, shift, rf, rs, call))
    _cap = ('\\caption{\\textbf{Post-hoc sensitivity check, not the pre-registered analysis.} '
            'Onset under the pre-registered first-crossing estimator and under a smooth estimator, '
            'which is the width where a logistic fit, with a ridge penalty of $10^{-3}$ on both '
            'coefficients, to the per-seed '
            'positive-delay indicator crosses probability $0.5$. Brackets are $95\\%%$ bootstrap '
            'intervals over seeds. $r_{\\rm first}$ uses the pre-registered offset '
            '$\\delta_{\\rm onset}=%+.3f$; $r_{\\rm smooth}$ uses the offset fitted on the primes '
            'under the same smooth estimator, $\\delta=%+.3f$, which is itself extrapolated (see '
            'text). At $n=121$ the first-crossing onset is not identified and the row carries no '
            'onset, no shift and no first-crossing residual. The smooth estimate is extrapolated off '
            'the measured width grid at %d moduli, marked $\\dagger$ (%s): those onsets are not '
            'identified on-grid under this rule, and their numbers are printed for completeness, '
            'not as on-grid measurements. At $n=143$ the fitted probability does not reach one half '
            'anywhere inside the grid, so the smooth onset, its interval and the shift and residual '
            'built on it are degenerate; they are printed for completeness only. Nothing in this '
            'table replaces the pre-registered verdicts of Table~\\ref{tab:permodulus}.}'
            % (DELTA_ONSET, d_smooth, len(_dag), ', '.join('$%d$' % n for n in _dag)))
    _tex = ('\\begin{table}[h!]\n\\centering\n' + _cap + '\n\\label{tab:sensitivity}\n'
            '\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{rcccccc}\n\\toprule\n'
            '$n$ & onset, first crossing & onset, smooth [95\\% CI] & shift & $r_{\\rm first}$ & '
            '$r_{\\rm smooth}$ & call, smooth \\\\\n\\midrule\n'
            + '\n'.join(_rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    open(os.path.join(ROOT, 'paper', 'tab', 't4.tex'), 'w').write(_tex)
    print('\nwrote paper/tab/t4.tex (%d rows, %d extrapolated)' % (len(_rows), len(_dag)))
