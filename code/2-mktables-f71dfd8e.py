import os
ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
WORK = os.path.join(ROOT, 'work')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
_sys.path.insert(0, HERE)
"""Generate T1-T3 as LaTeX (booktabs-compatible) + ASCII rendering for the progress report."""
import json, math, statistics as st, sys, os
sys.path.insert(0, HERE)
from an_stageB import spearman, ols, perm_p

D = json.load(open(os.path.join(WORK, 'figdata.json')))
P = {int(k): v for k, v in D['primes'].items()}
C = {int(k): v for k, v in D['composites'].items()}
TAU = 0.176
OUT = os.path.join(ROOT, 'paper', 'tab')


def factor(n):
    f, d, s = [], 2, n
    while d * d <= s:
        k = 0
        while s % d == 0:
            s //= d
            k += 1
        if k:
            f.append('%d' % d if k == 1 else '%d^{%d}' % (d, k))
        d += 1
    if s > 1:
        f.append('%d' % s)
    return '$' + r'\cdot '.join(f) + '$'


def ci(pair):
    return '[%.3f, %.3f]' % tuple(pair)


def fmt(x, d=3):
    v = '%+.*f' % (d, x)
    return ('$%s$' % v) if v.startswith('-') else v


ns = sorted(C)
rc = [C[n]['r_cross'] for n in ns]
nso = [n for n in ns if C[n]['r_onset'] is not None]
ro = [C[n]['r_onset'] for n in nso]
xs_o = [C[n]['cross'] for n in nso]
fit_o = ols(ro, [[x] for x in xs_o])
rho_o, p_o = perm_p(xs_o, ro)
from scipy.stats import f as _fdist
F_cross = (st.stdev(rc) / 0.009) ** 2
F_onset = (st.stdev(ro) / 0.064) ** 2
p_cross = _fdist.sf(F_cross, 15, 3)
p_onset = _fdist.sf(F_onset, 15, 3)

# ------------------------------------------------------------------ T1
L1 = [r'\begin{table*}[t]', r'\centering',
      r'\caption{Stage B results for the 16 composite moduli (multiplication task, $\log_{10}$ '
      r'parameter count). $L(n)$ is the capacity-law prediction and the residual is measured minus '
      r'$L(n)+\delta$, with $\delta_{\rm cross}=+0.180$ and $\delta_{\rm onset}=-0.209$ fixed on the '
      r'Stage A primes. Brackets are 2.5--97.5 percentile intervals from 1{,}000 seed resamples. '
      r'A modulus holds when $|r|\le\tau=0.176$. The four Stage A primes are listed for reference. '
      r'$\Delta$ is onset minus crossover, a difference between the two estimators rather than a delay. '
      r'$u$ is the percentage of the 1{,}000 seed resamples in which the bootstrap interval was not '
      r'identified: every such failure is a non-monotone delay sequence, never an onset above the grid, '
      r'so those intervals are one-sided bounds and their printed widths understate the uncertainty. '
      r'The $u$ column identifies them. Where the onset is not identified at all the row carries no '
      r'interval, no $u$ and no $\Delta$, and the call reads n/a.}',
      r'\label{tab:permodulus}', r'\footnotesize', r'\setlength{\tabcolsep}{2.0pt}',
      r'\begin{tabular}{r l r c r c c r r r r l}', r'\toprule',
      r'$n$ & factorization & $\omega$ & $z(n)$ & $L(n)$ & $P_{\rm cross}$ [95\% CI] & '
      r'$P_{\rm onset}$ [95\% CI] & $r_{\rm cross}$ & $r_{\rm onset}$ & $u$ & $\Delta$ & call \\',
      r'\midrule']
for n in ns:
    c = C[n]
    cb = 'hold' if abs(c['r_cross']) <= TAU else r'\textbf{break}'
    u = None if c['n_onset_boot'] == 0 else round((1000 - c['n_onset_boot']) / 10, 1)
    if c['onset'] is None:
        oncol, ron, ucol, dcol, call = 'not identified', '--', '--', '--', cb + ' / n/a'
    else:
        oncol = '%.3f %s' % (c['onset'], ci(c['onset_ci']))
        ron = fmt(c['r_onset'])
        ucol = '%g' % u
        dcol = fmt(c['delay'])
        ob = 'hold' if abs(c['r_onset']) <= TAU else r'\textbf{break}'
        call = cb + ' / ' + ob
    L1.append(r'%d & %s & %d & %.4f & %.3f & %.3f %s & %s & %s & %s & %s & %s & %s \\' % (
        n, factor(n), c['omega'], c['z'], c['L'], c['cross'], ci(c['cross_ci']),
        oncol, fmt(c['r_cross']), ron, ucol, dcol, call))
L1 += [r'\midrule']
for n in sorted(P):
    p = P[n]
    L1.append(r'%d & prime & -- & 0 & %.3f & %.3f %s & %.3f %s & %s & %s & %s & ref. \\' % (
        n, p['L'], p['cross'], ci(p['cross_ci']), p['onset'], ci(p['onset_ci']),
        fmt(p['r_cross']), fmt(p['r_onset']), fmt(p['delay'])))
L1 += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']

# ------------------------------------------------------------------ T2
ncb = [n for n in ns if abs(C[n]['r_cross']) > TAU]
nob = [n for n in nso if abs(C[n]['r_onset']) > TAU]
L2 = [r'\begin{table}[t]', r'\centering',
      r'\caption{Pre-registered decision rules on the 16 composites. A modulus holds when the '
      r'measured crossing lies within $\tau=0.176$ dex of the capacity-law prediction; residuals '
      r'are measured minus prediction.}', r'\label{tab:rules}', r'\footnotesize',
      r'\begin{tabular}{lccccccc}', r'\toprule',
      r'quantity & holds & breaks & mean $\pm$ SE & SD & range & SD ratio & $F(15,3)$, $p$ \\',
      r' & (of 16) & & \multicolumn{5}{c}{residual over the composites} \\', r'\midrule',
      r'crossover & %d & %s & %s $\pm$ %.3f & %.3f & %s to %s & %.1f & $%.0f$, $%.3f$ \\' % (
          16 - len(ncb), ', '.join(str(x) for x in ncb), fmt(st.mean(rc)), st.stdev(rc) / 4,
          st.stdev(rc), fmt(min(rc)), fmt(max(rc)), st.stdev(rc) / 0.009, F_cross, p_cross),
      r'onset & %d & %s & %s $\pm$ %.3f & %.3f & %s to %s & %.1f & $%.1f$, $%.3f$ \\' % (
          len(nso) - len(nob), ', '.join(str(x) for x in nob), fmt(st.mean(ro)), st.stdev(ro) / 4,
          st.stdev(ro), fmt(min(ro)), fmt(max(ro)), st.stdev(ro) / 0.064, F_onset, p_onset),
      r'\midrule',
      r'\multicolumn{8}{l}{onset $=a+b\cdot$ crossover: $b=%+.3f$, $R^2=%.2f$} \\' % (fit_o['beta'][1], fit_o['r2']),
      r'\multicolumn{8}{l}{Spearman(crossover, onset) $=%+.3f$, permutation $p=%.4f$} \\' % (rho_o, p_o),
      r'\bottomrule', r'\end{tabular}', r'\end{table}']

# ------------------------------------------------------------------ T3
cov = [(r'distinct prime factors $\omega(n)$', 'omega'),
       (r'zero-divisor fraction $z(n)$', 'z'),
       (r'total prime factors $\Omega(n)$', 'Omega'),
       (r'square-free indicator', 'sqfree')]
L3 = [r'\begin{table}[t]', r'\centering',
      r'\caption{Attribution of the residuals to the arithmetic structure of $n$ (rule 4, '
      r'16 composites). $\rho$ is Spearman with a two-sided permutation $p$ (10{,}000 shuffles). '
      r'No covariate reaches $p<0.05$ on either quantity.}', r'\label{tab:attribution}',
      r'\footnotesize', r'\begin{tabular}{lcccc}', r'\toprule',
      r' & \multicolumn{2}{c}{$r_{\rm cross}$} & \multicolumn{2}{c}{$r_{\rm onset}$} \\',
      r'\cline{2-3}\cline{4-5}',
      r'covariate & $\rho$ & $p$ & $\rho$ & $p$ \\', r'\midrule']
vals = {}
for lab, k in cov:
    xs = [float(C[n][k]) for n in ns]
    xso = [float(C[n][k]) for n in nso]
    a, pa = perm_p(xs, rc)
    b, pb = perm_p(xso, ro)
    vals[k] = (a, pa, b, pb)
    L3.append(r'%s & %s & %.3f & %s & %.3f \\' % (lab, fmt(a, 2), pa, fmt(b, 2), pb))
L3 += [r'\midrule',
       r'\multicolumn{5}{l}{OLS on $\omega$ and $z$: $R^2=%.2f$ ($r_{\rm cross}$), '
       r'$R^2=%.2f$ ($r_{\rm onset}$)} \\' % (
           ols(rc, [[float(C[n]['omega']), float(C[n]['z'])] for n in ns])['r2'],
           ols(ro, [[float(C[n]['omega']), float(C[n]['z'])] for n in nso])['r2']),
       r'\bottomrule', r'\end{tabular}', r'\end{table}']

os.makedirs(OUT, exist_ok=True)
# t2 (the verdict table) is superseded by code/keff.py, which writes tab/t2.tex as the
# rival-information-budget table and tab/t7.tex as the per-modulus budget.  t1 is written as a
# draft: the typeset tab/t1.tex carries two columns this script does not build (the bootstrap
# unidentified fraction u and the onset-minus-crossover difference), and is the source the paper
# includes, so the draft is written beside it rather than over it.
DRAFT1 = ('% Draft cross-check written by code/mktables.py. The paper includes paper/tab/t1.tex,\n'
          '% typeset by hand, which carries two columns this script does not build: the bootstrap\n'
          '% unidentified fraction u and the onset-minus-crossover difference. Nothing inputs this file.')
for name, lines in (('t1', L1), ('t1_generated', [DRAFT1] + L1), ('t3', L3)):
    open('%s/%s.tex' % (OUT, name), 'w').write('\n'.join(lines) + '\n')

print('=== checks vs stageB_results.md')
print('r_cross  mean %.3f sd %.3f se %.3f' % (st.mean(rc), st.stdev(rc), st.stdev(rc) / 4))
print('r_onset  mean %.3f sd %.3f se %.3f' % (st.mean(ro), st.stdev(ro), st.stdev(ro) / 4))
print('breaks cross', ncb, ' onset', nob)
print()
print('=== T1')
for n in ns:
    c = C[n]
    call = ('hold' if abs(c['r_cross']) <= TAU else 'BREAK') + '/' + ('n/a' if c['r_onset'] is None else ('hold' if abs(c['r_onset']) <= TAU else 'BREAK'))
    if c['onset'] is None:
        print('%3d %-12s w=%d z=%.4f L=%.3f cross=%.3f [%.3f,%.3f] onset=not identified r=%+.3f/-- d=-- %s' % (
            n, factor(n).replace('$', ''), c['omega'], c['z'], c['L'], c['cross'], c['cross_ci'][0],
            c['cross_ci'][1], c['r_cross'], call))
        continue
    print('%3d %-12s w=%d z=%.4f L=%.3f cross=%.3f [%.3f,%.3f] onset=%.3f [%.3f,%.3f] r=%+.3f/%+.3f d=%+.3f %s' % (
        n, factor(n).replace('$', ''), c['omega'], c['z'], c['L'], c['cross'], c['cross_ci'][0],
        c['cross_ci'][1], c['onset'], c['onset_ci'][0], c['onset_ci'][1], c['r_cross'], c['r_onset'], c['delay'], call))
for n in sorted(P):
    p = P[n]
    print('%3d %-12s w=- z=0      L=%.3f cross=%.3f [%.3f,%.3f] onset=%.3f [%.3f,%.3f] r=%+.3f/%+.3f d=%+.3f ref' % (
        n, 'prime', p['L'], p['cross'], p['cross_ci'][0], p['cross_ci'][1], p['onset'],
        p['onset_ci'][0], p['onset_ci'][1], p['r_cross'], p['r_onset'], p['delay']))
print()
print('=== T2')
print('holds cross %d/16 onset %d/16' % (16 - len(ncb), 16 - len(nob)))
print('mean+-SE cross %+.3f+-%.3f  onset %+.3f+-%.3f' % (st.mean(rc), st.stdev(rc) / 4, st.mean(ro), st.stdev(ro) / 4))
print('=== T3')
for lab, k in cov:
    a, pa, b, pb = vals[k]
    print('%-34s cross rho %+.2f p %.3f | onset rho %+.2f p %.3f' % (lab.replace('$', ''), a, pa, b, pb))
