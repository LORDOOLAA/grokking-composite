#!/usr/bin/env python3
"""Split test: can the shortfall be predicted modulus by modulus?

Section 4.5.  Each of the sixteen moduli is held out in turn and predicted
from the other fifteen, first by the constant model (the mean of the other
fifteen residuals) and then by each of ten arithmetic covariates of n.  The
held-out prediction is the test: a covariate that only fits the sixteen points
in sample is of no use to a reader who wants the budget for a new modulus.

Reads work/keff_moduli.json, which code/keff.py writes from the two ledgers.
Prints every number quoted in the paragraph.
"""
import json
import math
import random
import statistics as st

COMPS = (98, 100, 105, 106, 108, 110, 114, 117, 119, 121, 125, 130, 134, 135, 138, 143)
NPERM = 4000


def factor(n):
    f, m, p = {}, n, 2
    while p * p <= m:
        while m % p == 0:
            f[p] = f.get(p, 0) + 1
            m //= p
        p += 1 if p == 2 else 2
    if m > 1:
        f[m] = f.get(m, 0) + 1
    return f


def phi(n):
    return sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)


def n_divisors(n):
    return sum(1 for k in range(1, n + 1) if n % k == 0)


def zero_divisor_fraction(n):
    return 1.0 - phi(n) / n


def covariates(n):
    f = factor(n)
    pp = [p ** e for p, e in f.items()]
    return dict(omega=len(f), Omega=sum(f.values()), z=zero_divisor_fraction(n),
                sqfree=1 if all(e == 1 for e in f.values()) else 0,
                phi_frac=phi(n) / n, ndiv=n_divisors(n), maxp_frac=max(f) / n,
                maxpp_frac=max(pp) / n, rad_frac=math.prod(f) / n,
                logn=math.log10(n))


NAMES = [('omega', 'distinct prime factors'), ('Omega', 'total prime factors'),
         ('z', 'zero-divisor fraction'), ('sqfree', 'square-free indicator'),
         ('phi_frac', 'Euler phi over n'), ('ndiv', 'number of divisors'),
         ('maxp_frac', 'largest prime factor over n'), ('maxpp_frac', 'largest prime power over n'),
         ('rad_frac', 'square-free kernel over n'), ('logn', 'log10 n')]


def rmse(v):
    return math.sqrt(st.mean([x * x for x in v]))


def loo_const(y):
    return [y[i] - st.mean(y[:i] + y[i + 1:]) for i in range(len(y))]


def loo_linear(x, y):
    """Held-out prediction of each point by a straight line fitted to the other fifteen."""
    out = []
    for i in range(len(y)):
        xs = x[:i] + x[i + 1:]
        ys = y[:i] + y[i + 1:]
        mx, my = st.mean(xs), st.mean(ys)
        sxx = sum((a - mx) ** 2 for a in xs)
        b = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / sxx if sxx else 0.0
        out.append(y[i] - (my + b * (x[i] - mx)))
    return out


def perm_p(x, y, rng, nperm=NPERM):
    """One-sided permutation p for the held-out RMSE improvement over the constant model."""
    base = rmse(loo_const(y))
    obs = rmse(loo_linear(x, y))
    cnt = 0
    yy = list(y)
    for _ in range(nperm):
        rng.shuffle(yy)
        if rmse(loo_linear(x, yy)) <= obs:
            cnt += 1
    return obs, (1 + cnt) / (1 + nperm), base


def main():
    d = json.load(open('work/keff_moduli.json'))
    ratio = [d[str(n)]['ratio'] for n in COMPS]
    y = [d[str(n)]['r_cross'] for n in COMPS]

    print('=== 1. the constant model, each modulus held out')
    e = loo_const(y)
    e0 = y
    print('held-out RMSE %.3f dex, against %.3f dex for predicting no shortfall (%.0f%% reduction)' % (
        rmse(e), rmse(e0), 100 * (1 - rmse(e) / rmse(e0))))
    print('observed spread of the sixteen: %.3f dex; held-out RMSE / spread = %.2f' % (
        st.stdev(y), rmse(e) / st.stdev(y)))
    pred = [y[i] - e[i] for i in range(len(y))]
    sign = sum(1 for a, b in zip(pred, y) if (a > 0) == (b > 0))
    print('sign of the held-out prediction matches the measured residual for %d of %d' % (sign, len(y)))

    er = [ratio[i] - st.mean(ratio[:i] + ratio[i + 1:]) for i in range(len(ratio))]
    predr = [ratio[i] - er[i] for i in range(len(ratio))]
    rel = [abs(er[i]) / predr[i] for i in range(len(er))]
    print('held-out error in K_eff/K units: median |error| %.3f, mean |error| %.3f, RMSE %.3f' % (
        st.median([abs(x) for x in er]), st.mean([abs(x) for x in er]), rmse(er)))
    print('median relative error %.3f (%.0f%%), mean relative error %.3f' % (
        st.median(rel), 100 * st.median(rel), st.mean(rel)))
    print('mean K_eff/K %.3f, SD %.3f, spread of the sixteen in ratio units %.3f' % (
        st.mean(ratio), st.stdev(ratio), rmse([x - st.mean(ratio) for x in ratio])))

    m, s, n = st.mean(ratio), st.stdev(ratio), len(ratio)
    t = 2.131
    lo = m - t * s * math.sqrt(1 + 1 / n)
    hi = m + t * s * math.sqrt(1 + 1 / n)
    print('95%% prediction interval for a new modulus: %.2f to %.2f (t=%.3f, sd %.3f, n=%d)' % (
        lo, hi, t, s, n))
    lo2 = 10 ** (st.mean(y) - t * st.stdev(y) * math.sqrt(1 + 1 / n))
    hi2 = 10 ** (st.mean(y) + t * st.stdev(y) * math.sqrt(1 + 1 / n))
    print('the same interval computed in dex and converted: %.2f to %.2f' % (lo2, hi2))
    rngb = random.Random(7)
    bs = []
    for _ in range(4000):
        smp = [ratio[rngb.randrange(n)] for _ in range(n)]
        bs.append(st.mean(smp) + rngb.choice([-1, 1]) * st.stdev(smp) * math.sqrt(1 + 1 / n))
    bs.sort()
    print('bootstrap percentile interval: %.2f to %.2f' % (bs[100], bs[3899]))

    print()
    print('=== 2. ten arithmetic covariates as held-out predictors')
    rng = random.Random(5)
    rows = []
    for key, tex in NAMES:
        x = [covariates(n)[key] for n in COMPS]
        obs, p, base = perm_p(x, y, rng)
        rows.append((obs, p, key, tex, base))
    rows.sort()
    for obs, p, key, tex, base in rows:
        print('%-12s LOO RMSE %.4f  p %.3f   (constant %.4f)' % (key, obs, p, base))
    best = rows[0]
    print('best: %s, %.4f against %.4f, p = %.3f' % (best[2], best[0], best[4], best[1]))

    keep = [i for i, nn in enumerate(COMPS) if nn not in (106, 134)]
    yk = [y[i] for i in keep]
    for key in ('maxp_frac', 'maxpp_frac'):
        xb = [covariates(n)[key] for n in COMPS]
        xk = [xb[i] for i in keep]
        print('dropping n=106 and n=134: %s %.4f against constant %.4f' % (
            key, rmse(loo_linear(xk, yk)), rmse(loo_const(yk))))


if __name__ == '__main__':
    main()
