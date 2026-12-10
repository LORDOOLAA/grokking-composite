#!/usr/bin/env python3
"""Level errors at the measured crossing.

Discussion, paragraph "why the crossing survives".  At each modulus's measured
crossing width, the measured generalisation and memorisation times are read off
the cell means by linear interpolation in log10 P between the two bracketing
widths (the same interpolation the crossing estimator uses), and each is
compared with its own law evaluated at the same parameter count.  The six
numbers quoted in that paragraph are printed below.

Reads only data/ledger_stageA.jsonl, data/ledger_stageD.jsonl, work/figdata.json
and pipeline/law.py.  No new runs.
"""
import json
import math
import statistics as st
import sys

sys.path.insert(0, 'pipeline')
import law
import analyze
import figdata

COMPS = (98, 100, 105, 106, 108, 110, 114, 117, 119, 121, 125, 130, 134, 135, 138, 143)


def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den


def interp_at(pts, lc, idx):
    """Linear interpolation in log10 P of column idx at log10 P = lc."""
    for (x0, *a), (x1, *b) in zip(pts, pts[1:]):
        if x0 <= lc <= x1:
            t = (lc - x0) / (x1 - x0)
            return a[idx - 1] + t * (b[idx - 1] - a[idx - 1])
    return None


def law_gen(n, lp):
    return math.log10(law.A) + law.a * math.log10(n) - law.b * lp


def law_mem(n, lp):
    k = 0.5 * n * n * math.log2(n + 2)
    return math.log10(law.B) + law.GAMMA * k / (law.C * 10 ** lp) / math.log(10)


def main():
    a = analyze.load('data/ledger_stageA.jsonl')
    b = analyze.load('data/ledger_stageD.jsonl')
    fig = {int(k): v for k, v in json.load(open('work/figdata.json'))['composites'].items()}

    gen, mem, res, lcs = [], [], [], []
    for recs, ns in ((a, (97, 113, 127, 139)), (b, COMPS)):
        bys = figdata.by_modulus(recs, ns)
        for n in ns:
            if n not in COMPS:
                continue
            cs = figdata.cells_from(bys[n], n)
            lc = figdata.crossing(cs)
            pts = sorted((math.log10(c['P']), math.log10(c['Tgen']), math.log10(c['Tmem']))
                         for c in cs.values() if c['Tgen'] and c['Tmem'])
            gen.append(interp_at(pts, lc, 1) - law_gen(n, lc))
            mem.append(interp_at(pts, lc, 2) - law_mem(n, lc))
            res.append(fig[n]['r_cross'])
            lcs.append((n, lc))

    diff = [m - g for g, m in zip(gen, mem)]
    lvl = [(g + m) / 2 for g, m in zip(gen, mem)]
    print('moduli: %d' % len(gen))
    print('generalisation time above its law:  median %+.3f dex, median |error| %.3f' % (
        st.median(gen), st.median([abs(x) for x in gen])))
    print('memorisation time above its law:    median %+.3f dex' % st.median(mem))
    print('mean of the two errors per modulus: median %.3f dex (factor %.2f)' % (
        st.median(lvl), 10 ** st.median(lvl)))
    print('difference mem - gen:               median %+.3f dex' % st.median(diff))
    print('Pearson(difference, crossing residual) %+.2f' % pearson(diff, res))
    print("the law's own mem - gen gap at the measured width: median %+.3f dex" % st.median(
        [law_mem(n, lc) - law_gen(n, lc) for n, lc in lcs]))


if __name__ == '__main__':
    main()
