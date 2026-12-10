"""The effective information budget of the crossover, and where its spread comes from.

Everything here is arithmetic on the two ledgers and on the published law. No run is
added, nothing is fitted to the composites except the quantity being reported.

What it computes
  1. The effective budget.  For each modulus the law is solved for the value of K that
     puts its crossover at the measured crossover (after the prime-calibrated offset), so
     K_eff/K is the factor by which a composite's information budget differs from the
     law's alpha n^2 log2(n+2).  The inversion is exact; the local elasticity
     d log10 P / d log10 K of the law is also reported, because it varies with n and a
     single linear factor is only an approximation to it.
  2. Rival budgets.  Four candidate forms for K, each recalibrated on the four primes by
     the same median-offset rule, and their composite residuals.
  3. The variance decomposition.  Per-seed crossovers exist at every modulus, so the
     seed noise of the crossover can be measured directly instead of inferred.  The
     between-modulus variance is what is left of the observed spread once the sampling
     error of a ten-seed cell is removed.  Two versions are reported: the sampling error
     measured by the seed bootstrap, and the conservative version that treats a ten-seed
     cell as no better than a single seed.
  4. Eleven arithmetic covariates of n against both residuals, with a permutation test.

Writes work/keff.json and the three table sources tab/t2.tex, tab/t7.tex
and tab/t8_covariates.tex. Prints every number quoted in the text.

Usage: python3 code/keff.py   (after code/figdata.py, which it imports the estimators from)
"""
import json
import math
import os
import random
import statistics as st
import sys
from collections import defaultdict

ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
WORK = os.path.join(ROOT, 'work')
TAB = os.path.join(ROOT, 'paper', 'tab')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
sys.path.insert(0, HERE)
import law
import analyze
import figdata

DELTA_CROSS = 0.180      # prime-calibrated offset, fixed in prereg/baseline.md
TAU = 0.176
COMPS = (98, 100, 105, 106, 108, 110, 114, 117, 119, 121, 125, 130, 134, 135, 138, 143)
PRIMES = (97, 113, 127, 139)
NPERM = 20000


# ---------------------------------------------------------------- arithmetic of n

def factor(n):
    f, d = {}, 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def phi(n):
    r = n
    for p in factor(n):
        r -= r // p
    return r


def n_divisors(n):
    r = 1
    for e in factor(n).values():
        r *= e + 1
    return r


def zero_divisor_fraction(n):
    """Fraction of ordered pairs (a,b), 1 <= a,b <= n-1, with ab = 0 mod n."""
    c = 0
    for a in range(1, n):
        for b in range(1, n):
            if (a * b) % n == 0:
                c += 1
    return c / ((n - 1) ** 2)


def k_law(n):
    return 0.5 * n * n * math.log2(n + 2)


def k_crt(n):
    """Bits for the prime-power sub-tables alone: 0.5 sum over q=p^e of q^2 log2(q+2)."""
    return sum(0.5 * (p ** e) ** 2 * math.log2(p ** e + 2) for p, e in factor(n).items())


# ---------------------------------------------------------------- the law

def l_from_K(n, K):
    """The lower crossover of the fitted law in log10 P, for information budget K.

    Same construction as pipeline/law.py: scan for the first sign change of
    log T_gen - log T_mem from below, then bisect.
    """
    def h(lp):
        P = 10.0 ** lp
        lg = math.log(law.A) + law.a * math.log(n) - law.b * math.log(P)
        lm = math.log(law.B) + law.GAMMA * K / (law.C * P)
        return lg - lm
    lo, hi = 0.0, 9.0
    px, ph = lo, h(lo)
    for i in range(1, 20001):
        x = lo + (hi - lo) * i / 20000.0
        hx = h(x)
        if ph * hx < 0:
            l, r = px, x
            for _ in range(80):
                m = (l + r) / 2
                if h(l) * h(m) <= 0:
                    r = m
                else:
                    l = m
            return (l + r) / 2
        px, ph = x, hx
    return None


def k_eff(n, l_cross):
    """Exact inversion: the budget K that puts the law's crossover at l_cross.

    From  ln A + a ln n - b ln P = ln B + gamma K / (C P).
    """
    P = 10.0 ** l_cross
    val = math.log(law.A / law.B) + law.a * math.log(n) - law.b * math.log(P)
    return law.C * P * val / law.GAMMA


def elasticity(n, lp):
    """d log10 P / d log10 K of the law at crossover lp."""
    f = law.GAMMA * k_law(n) / (law.C * 10.0 ** lp)
    return -f / (law.b - f)


BUDGETS = [
    ('law', r'$\alpha n^{2}\log_2(n+2)$', lambda n: k_law(n)),
    ('log2n', r'$\alpha n^{2}\log_2 n$', lambda n: 0.5 * n * n * math.log2(n)),
    ('nolog', r'$\alpha n^{2}$, log term dropped', lambda n: 0.5 * n * n),
    ('crt', r'$\alpha\sum_i q_i^{2}\log_2(q_i+2)$', k_crt),
]


# ---------------------------------------------------------------- estimators

def bootstrap_sd(by, n, k=1000, seed=11):
    """Seed bootstrap of the crossover, returning its SD (same scheme as figdata.bootstrap)."""
    rng = random.Random(seed)
    dims = sorted(by)
    crs = []
    for _ in range(k):
        sub = {}
        for dim in dims:
            d = by[dim]
            ks = sorted(d['task'])
            pick = [rng.choice(ks) for _ in ks]
            sub[dim] = dict(task={i: d['task'][x] for i, x in enumerate(pick)},
                            rand={i: d['rand'][x] for i, x in enumerate(pick) if x in d['rand']})
        c = figdata.crossing(figdata.cells_from(sub, n))
        if c is not None:
            crs.append(c)
    return (st.stdev(crs) if len(crs) > 1 else None), len(crs)


def per_seed_crossings(by, n):
    """Each seed's own crossover, from the matched task and random-label run at each width."""
    per = defaultdict(list)
    for dim, d in by.items():
        for s, t in d['task'].items():
            r = d['rand'].get(s)
            if r is None:
                continue
            if t.get('e_val99') and r.get('saturated') and r.get('e_sat'):
                per[s].append((law.params(dim, n), r['e_sat'], t['e_val99']))
    out = {}
    for s, pts in per.items():
        pts = sorted((math.log10(p), math.log10(m) - math.log10(g)) for p, m, g in pts)
        c = None
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if y0 > 0 and y1 <= 0:
                c = x0 + (x1 - x0) * y0 / (y0 - y1)
                break
        out[s] = (c, len(pts))
    return out


def pearson(x, y):
    n = len(x)
    mx, my = st.mean(x), st.mean(y)
    sx = math.sqrt(sum((v - mx) ** 2 for v in x))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def rank(x):
    """Average ranks, so the permutation test is on Spearman's rho (the pre-registered statistic)."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def perm_p(x, y, rng, nperm=NPERM):
    x, y = rank(x), rank(y)
    r = abs(pearson(x, y))
    y = list(y)
    hits = 0
    for _ in range(nperm):
        rng.shuffle(y)
        if abs(pearson(x, y)) >= r - 1e-12:
            hits += 1
    return r, (hits + 1) / (nperm + 1)


def thou(x):
    return '{:,}'.format(int(round(x))).replace(',', '{,}')


def chi2_3_cdf(x):
    return math.erf(math.sqrt(x / 2.0)) - math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0)


# ---------------------------------------------------------------- main

def main():
    A = analyze.load(os.path.join(DATA, 'ledger_stageA.jsonl'))
    B = analyze.load(os.path.join(DATA, 'ledger_stageD.jsonl'))
    rec = {}
    for recs, ns in ((A, PRIMES), (B, COMPS)):
        bys = figdata.by_modulus(recs, ns)
        for n in ns:
            cs = figdata.cells_from(bys[n], n)
            cr = figdata.crossing(cs)
            on = figdata.onset(cs)
            L = law.log10_cross_law(n, '*')
            r = dict(n=n, L=L, cross=cr, onset=on,
                     r_cross=cr - (L + DELTA_CROSS),
                     r_onset=None if on is None else on - (L - 0.209))
            K = k_law(n)
            ke = k_eff(n, cr - DELTA_CROSS)
            r.update(K=K, K_eff=ke, ratio=ke / K, elasticity=elasticity(n, cr - DELTA_CROSS),
                     K_crt=k_crt(n))
            sd, nb = bootstrap_sd(bys[n], n)
            ps = per_seed_crossings(bys[n], n)
            got = [v[0] for v in ps.values() if v[0] is not None]
            r.update(bs_sd=sd, n_boot=nb, n_seeds=len(ps), n_seed_cross=len(got),
                     seed_sd=st.stdev(got) if len(got) > 1 else None)
            rec[n] = r

    out = {}

    # ---- 1. the effective budget
    rat = [rec[n]['ratio'] for n in COMPS]
    out['ratio'] = dict(mean=st.mean(rat), sd=st.stdev(rat), min=min(rat), max=max(rat),
                        argmin=COMPS[rat.index(min(rat))], argmax=COMPS[rat.index(max(rat))],
                        n_below=sum(1 for x in rat if x < 1))
    el = [rec[n]['elasticity'] for n in COMPS]
    out['elasticity'] = dict(min=min(el), max=max(el), mean=st.mean(el))

    # ---- 2. rival budgets
    meas = {n: rec[n]['cross'] for n in rec}
    rival = []
    for key, tex, f in BUDGETS:
        Lv = {n: l_from_K(n, f(n)) for n in meas}
        off = st.median([meas[n] - Lv[n] for n in PRIMES])
        if key == 'law':
            # The law's own row is the pre-registered residual column: its offset is
            # delta_cross = +0.180, fixed on these same four primes in prereg/baseline.md
            # and rounded there to three decimals (the unrounded median is 0.180496).
            # Using it keeps this row identical to the r_cross column of Tables 1 and 2
            # instead of differing from it in the third decimal.
            off = DELTA_CROSS
        rr = [meas[n] - Lv[n] - off for n in COMPS]
        sh = [rec[n]['L'] - Lv[n] for n in COMPS]
        rival.append(dict(key=key, tex=tex, offset=off, mean=st.mean(rr), sd=st.stdev(rr),
                          rmse=math.sqrt(st.mean([x * x for x in rr])),
                          worst=max(abs(x) for x in rr),
                          shift_min=min([x for x in sh if abs(x) > 1e-6] or [0.0]),
                          shift_max=max(sh),
                          shift=[sh[i] for i in range(len(COMPS))],
                          resid=rr,
                          gap_min=(min([meas[n] - Lv[n] - off for i, n in enumerate(COMPS)
                                        if abs(sh[i]) > 1e-6] or [0.0])),
                          gap_max=(max([meas[n] - Lv[n] - off for i, n in enumerate(COMPS)
                                        if abs(sh[i]) > 1e-6] or [0.0])),
                          n_informative=sum(1 for x in sh if abs(x) > 1e-6),
                          coincident=[n for i, n in enumerate(COMPS) if abs(sh[i]) <= 1e-6]))
    out['rival'] = rival
    crt = [r for r in rival if r['key'] == 'crt'][0]

    # ---- 3. the variance decomposition
    cr = [rec[n]['r_cross'] for n in COMPS]
    s_tot = st.stdev(cr)
    bs = [rec[n]['bs_sd'] for n in COMPS]
    seed = [rec[n]['seed_sd'] for n in COMPS]
    v_tot = s_tot ** 2
    v_boot = st.mean(bs) ** 2          # primary: the mean of the sixteen bootstrap SDs
    v_boot_rms = st.mean([x * x for x in bs])
    seed_rms = math.sqrt(st.mean([x * x for x in seed]))
    v_seed = seed_rms ** 2
    pr = [rec[n]['r_cross'] for n in PRIMES]
    s_prime = st.stdev(pr)
    # Seed noise alone, on the primes: the per-seed crossing varies by this much, so a
    # ten-seed mean carries that much over sqrt(10). This is the null the quartet's own
    # standard deviation should be judged against; the between-modulus spread of the
    # composites is the quantity in dispute and cannot serve as the null for it.
    seed_prime = st.mean([rec[n]['seed_sd'] for n in PRIMES])
    v_seednoise = (seed_prime / math.sqrt(10)) ** 2
    dec = dict(mean=st.mean(cr), sd=s_tot, se=s_tot / math.sqrt(len(cr)),
               seed_sd_mean=st.mean(seed), seed_sd_rms=seed_rms,
               seed_sd_min=min(seed), seed_sd_min_n=COMPS[seed.index(min(seed))],
               seed_sd_max=max(seed), seed_sd_max_n=COMPS[seed.index(max(seed))],
               seed_sd_primes=st.mean([rec[n]['seed_sd'] for n in PRIMES]),
               bs_sd_mean=st.mean(bs), bs_sd_median=st.median(bs), bs_sd_max=max(bs),
               sd_between_rms=math.sqrt(v_tot - v_boot_rms),
               share_rms=(v_tot - v_boot_rms) / v_tot,
               sd_between_boot=math.sqrt(v_tot - v_boot),
               share_boot=(v_tot - v_boot) / v_tot,
               sd_between_seed=math.sqrt(v_tot - v_seed),
               share_seed=(v_tot - v_seed) / v_tot,
               prime_resid=pr, prime_sd=s_prime,
               p_boot=chi2_3_cdf(3 * (s_prime / math.sqrt(v_tot - v_boot)) ** 2),
               p_seed=chi2_3_cdf(3 * (s_prime / math.sqrt(v_tot - v_seed)) ** 2),
               expected_sd4_boot=0.9213 * math.sqrt(v_tot - v_boot),
               seed_sd_prime=seed_prime,
               sd10_seednoise=math.sqrt(v_seednoise),
               expected_sd4_seednoise=0.9213 * math.sqrt(v_seednoise),
               p_seednoise=chi2_3_cdf(3 * (s_prime / math.sqrt(v_seednoise)) ** 2),
               n_seeds_all=all(rec[n]['n_seed_cross'] == rec[n]['n_seeds'] for n in rec))
    out['decomp'] = dec

    # ---- 4. covariates
    def cov(n):
        f = factor(n)
        pp = [p ** e for p, e in f.items()]
        return dict(omega=len(f), Omega=sum(f.values()), z=zero_divisor_fraction(n),
                    sqfree=1 if all(e == 1 for e in f.values()) else 0, n=n,
                    phi_frac=phi(n) / n, ndiv=n_divisors(n), maxp_frac=max(f) / n,
                    maxpp_frac=max(pp) / n, crt_ratio=k_crt(n) / k_law(n),
                    rad_frac=math.prod(f) / n)
    COV = [cov(n) for n in COMPS]
    names = [('omega', r'distinct prime factors $\omega(n)$'),
             ('z', r'zero-divisor fraction $z(n)$'),
             ('Omega', r'total prime factors $\Omega(n)$'),
             ('sqfree', r'square-free indicator'),
             ('n', r'$n$ itself'),
             ('phi_frac', r'$\varphi(n)/n$'),
             ('ndiv', r'number of divisors $d(n)$'),
             ('maxp_frac', r'largest prime factor $/\,n$'),
             ('maxpp_frac', r'largest prime power $/\,n$'),
             ('crt_ratio', r'CRT storage ratio $K_{\rm crt}/K$'),
             ('rad_frac', r'square-free kernel ${\rm rad}(n)/n$')]
    rng = random.Random(5)
    covrows = []
    for key, tex in names:
        x = [c[key] for c in COV]
        rc, pc = perm_p(x, cr, rng)
        ro, po = perm_p(x, [rec[n]['r_onset'] for n in COMPS if rec[n]['r_onset'] is not None], rng)
        covrows.append(dict(key=key, tex=tex, r_cross=rc, p_cross=pc, r_onset=ro, p_onset=po))
    out['covariates'] = covrows

    json.dump({str(k): v for k, v in rec.items()}, open(os.path.join(WORK, 'keff_moduli.json'), 'w'), indent=1)
    json.dump(out, open(os.path.join(WORK, 'keff.json'), 'w'), indent=1)

    # ---------------------------------------------------------------- print
    print('=== 1. effective budget')
    print('%-5s %-7s %-7s %-8s %-8s %-8s %-7s' % ('n', 'K', 'K_eff', 'K_eff/K', 'elast', 'seedSD', 'bootSD'))
    for n in COMPS:
        r = rec[n]
        print('%-5d %-7.0f %-7.0f %-8.3f %-8.2f %-8.3f %-7.3f' % (
            n, r['K'], r['K_eff'], r['ratio'], r['elasticity'], r['seed_sd'], r['bs_sd']))
    print('K_eff/K mean %.3f sd %.3f range %.3f (%d) to %.3f (%d); below 1: %d/16' % (
        out['ratio']['mean'], out['ratio']['sd'], out['ratio']['min'], out['ratio']['argmin'],
        out['ratio']['max'], out['ratio']['argmax'], out['ratio']['n_below']))
    print('elasticity d log10P/d log10K: %.2f to %.2f, mean %.2f' % (
        out['elasticity']['min'], out['elasticity']['max'], out['elasticity']['mean']))
    print()
    print('=== 2. rival budgets')
    for r in rival:
        print('%-6s offset %+.3f  mean %+.3f  SD %.3f  RMSE %.3f  worst %.3f  shift %.2f..%.2f' % (
            r['key'], r['offset'], r['mean'], r['sd'], r['rmse'], r['worst'],
            r['shift_min'], r['shift_max']))
    print('CRT: gap vs measured %.2f..%.2f dex, %d of 16 informative, coincident %s, factor %.0f..%.0f' % (
        crt['gap_min'], crt['gap_max'], crt['n_informative'], crt['coincident'],
        10 ** crt['shift_min'], 10 ** crt['shift_max']))
    print()
    print('=== 3. variance decomposition')
    print('residual mean %+.3f SD %.3f SE %.3f (n=16)' % (dec['mean'], dec['sd'], dec['se']))
    print('seed SD within modulus: mean %.3f rms %.3f range %.3f (%d) to %.3f (%d); primes %.3f' % (
        dec['seed_sd_mean'], dec['seed_sd_rms'], dec['seed_sd_min'], dec['seed_sd_min_n'],
        dec['seed_sd_max'], dec['seed_sd_max_n'], dec['seed_sd_primes']))
    print('bootstrap SD of a ten-seed cell: mean %.3f median %.3f max %.3f' % (
        dec['bs_sd_mean'], dec['bs_sd_median'], dec['bs_sd_max']))
    print('between-modulus SD, bootstrap error = mean of the 16 bootstrap SDs (quoted in the paper): '
          '%.4f, share %.1f%%;  with their root mean square: %.4f, share %.1f%%;  one seed as error: '
          '%.4f, share %.1f%%' % (
              dec['sd_between_boot'], 100 * dec['share_boot'], dec['sd_between_rms'], 100 * dec['share_rms'],
              dec['sd_between_seed'], 100 * dec['share_seed']))
    print('prime residuals %s SD %.3f; P(sample SD <= that | 4 draws) = %.4f / %.4f' % (
        ['%+.3f' % x for x in dec['prime_resid']], dec['prime_sd'], dec['p_boot'], dec['p_seed']))
    print('seed-noise null for the quartet: per-seed SD on the primes %.3f, ten-seed mean %.3f, '
          'expected SD of 4 draws %.3f, P(sample SD <= %.3f) = %.3f' % (
              dec['seed_sd_prime'], dec['sd10_seednoise'], dec['expected_sd4_seednoise'],
              dec['prime_sd'], dec['p_seednoise']))
    print('every modulus identifies a crossover for every seed: %s' % dec['n_seeds_all'])
    print()
    print('=== 4. covariates (permutation p, %d shuffles)' % NPERM)
    for c in covrows:
        print('%-12s cross rho %+.3f p %.3f   onset rho %+.3f p %.3f' % (
            c['key'], c['r_cross'], c['p_cross'], c['r_onset'], c['p_onset']))

    # ---------------------------------------------------------------- table sources
    with open(os.path.join(TAB, 't2.tex'), 'w') as fh:
        fh.write(r"""\begin{table}[t]
\centering
\caption{Four candidate information budgets for the memorisation cost $K$, each recalibrated on
the four primes by the same median-offset rule before it is scored on the composites, so that the
offset absorbs whatever level error a form carries. Residuals are measured minus the variant's own
prime-calibrated prediction, in dex of parameter count, over the sixteen composites. The last
column is how far the variant moves the law's own crossover, $L(n)-L_{\rm var}(n)$. Dropping the
logarithmic term is not separable here: the refitted offset ($1.296$ dex) absorbs the level and only
the scatter changes. The factored budget is not a re-parameterisation but a different claim, that
the network stores the prime-power sub-tables instead of the whole table; it is wrong by more than
the whole tolerance at every modulus where the two budgets differ. Within the factored row the
shift is $0.00$ at $n=121$ and $n=125$, where the two budgets coincide, so those two moduli sit
outside the printed range.}
\label{tab:budgets}
\footnotesize
\begin{tabular}{lrrrrrr}
\toprule
budget for $K$ & $\delta$ & mean $r$ & SD & RMSE & worst $|r|$ & shift in $L(n)$ \\
\midrule
""")
        for r in rival:
            if abs(r['shift_max']) < 1e-9 and abs(r['shift_min']) < 1e-9:
                sh = '--'
            elif max(abs(r['shift_min']), abs(r['shift_max'])) < 0.05:
                sh = '$<0.01$'
            else:
                sh = '$%.2f$ to $%.2f$' % (r['shift_min'], r['shift_max'])
            fh.write('%s & $%+.3f$ & $%+.3f$ & $%.3f$ & $%.3f$ & $%.3f$ & %s \\\\\n' % (
                r['tex'], r['offset'], r['mean'], r['sd'], r['rmse'], r['worst'], sh))
        fh.write(r"""\bottomrule
\end{tabular}
\end{table}
""")

    with open(os.path.join(TAB, 't7.tex'), 'w') as fh:
        fh.write(r"""\begin{table}[t]
\centering
\caption{The effective information budget per modulus. $K=\alpha n^{2}\log_2(n+2)$ is the
budget the law assigns; $K_{\rm eff}$ is the budget the law needs to place its crossover at the
measured crossover after the prime-calibrated offset, obtained by inverting the law rather than by
a linear approximation to it; $r$ is the measured crossover minus $L(n)+\delta_{\rm cross}$.
The sixteen ratios have mean $%.2f$ and standard deviation $%.2f$.}
\label{tab:keff}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rrrrrr}
\toprule
$n$ & $K$ (bits) & $K_{\rm eff}$ (bits) & $K_{\rm eff}/K$ & $L(n)$ & $r_{\rm cross}$ \\
\midrule
""" % (out['ratio']['mean'], out['ratio']['sd']))
        for n in COMPS:
            r = rec[n]
            fh.write('$%d$ & $%s$ & $%s$ & $%.3f$ & $%.3f$ & $%+.3f$ \\\\\n' % (
                n, thou(r['K']), thou(r['K_eff']), r['ratio'], r['L'], r['r_cross']))
        fh.write('\\midrule\n')
        fh.write('\\multicolumn{3}{l}{mean, sixteen composites} & $%.3f$ & & $%+.3f$ \\\\\n' % (
            out['ratio']['mean'], dec['mean']))
        fh.write('\\multicolumn{3}{l}{standard deviation} & $%.3f$ & & $%.3f$ \\\\\n' % (
            out['ratio']['sd'], dec['sd']))
        fh.write(r"""\bottomrule
\end{tabular}
\end{table}
""")

    print('\nwrote work/keff.json and tab/t2.tex, tab/t7.tex')


if __name__ == '__main__':
    main()
