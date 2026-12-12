import os
ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
WORK = os.path.join(ROOT, 'work')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
_sys.path.insert(0, HERE)
"""Render F1-F4 from /tmp/figdata.json. Print-size, colourblind-safe, direct labels."""
import json, math, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, HERE)
from an_stageB import spearman, ols, perm_p

D = json.load(open(os.path.join(WORK, 'figdata.json')))
P = {int(k): v for k, v in D['primes'].items()}
C = {int(k): v for k, v in D['composites'].items()}
DELTA_CROSS, DELTA_ONSET, TAU = 0.180, -0.209, 0.176
# printed law constants of Song and Ye; none of them is fitted here
LAW = dict(A=8.02e8, a=-0.452, b=1.11, B=2.94, gamma=15.5, C=0.784933, alpha=0.5)


def law_curves(n, xs):
    """The two laws of Eqs. (2) and (3) at modulus n, as log10 T against log10 P."""
    K = LAW['alpha'] * n * n * math.log2(n + 2)
    lg = [math.log10(LAW['A']) + LAW['a'] * math.log10(n) - LAW['b'] * x for x in xs]
    lm = [math.log10(LAW['B']) + LAW['gamma'] * K / (LAW['C'] * (10.0 ** x)) / math.log(10)
          for x in xs]
    return lg, lm
OUT = os.path.join(ROOT, 'paper', 'fig')

STYLE = {
    'prime':  dict(color='#000000', marker='s', label='prime $n$ (Stage A)', ms=4.0),
    'sqfree3': dict(color='#0072B2', marker='o', label='square-free, $\\omega=3$', ms=4.5),
    'nsf':    dict(color='#D55E00', marker='^', label='not square-free', ms=5.0),
    'tierB':  dict(color='#009E73', marker='D', label='square-free, $\\omega=2$', ms=4.2),
}
GROUPS = ('prime', 'sqfree3', 'nsf', 'tierB')

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 7.5, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'legend.frameon': False, 'lines.linewidth': 1.0,
})


def save(fig, name):
    fig.savefig('%s/%s.png' % (OUT, name), bbox_inches='tight', pad_inches=0.02)
    fig.savefig('%s/%s.pdf' % (OUT, name), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote %s/%s.{png,pdf}' % (OUT, name))


def grp(d):
    return 'prime' if d['n'] in (97, 113, 127, 139) else d['group']


# ---------------------------------------------------------------- F1 mechanism
def f1():
    pick = [105, 138, 100, 121, 106, 143]
    titles = {105: r'$n=105=3\cdot5\cdot7$', 138: r'$n=138=2\cdot3\cdot23$',
              100: r'$n=100=2^2\cdot5^2$', 121: r'$n=121=11^2$',
              106: r'$n=106=2\cdot53$', 143: r'$n=143=11\cdot13$'}
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.3), sharey=True)
    for ax, n in zip(axes.ravel(), pick):
        d = C[n]
        cells = [c for c in d['cells'] if c['Tgen'] or c['Tmem']]
        xg = [c['log10P'] for c in cells if c['Tgen']]
        yg = [math.log10(c['Tgen']) for c in cells if c['Tgen']]
        xm = [c['log10P'] for c in cells if c['Tmem']]
        ym = [math.log10(c['Tmem']) for c in cells if c['Tmem']]
        ax.plot(xg, yg, '-o', color='#0072B2', ms=2.4, lw=1.0)
        ax.plot(xm, ym, '-s', color='#D55E00', ms=2.2, lw=1.0)
        xl = np.linspace(min(xg + xm) - 0.03, max(xg + xm) + 0.03, 200)
        lg, lm = law_curves(n, xl)
        ax.plot(xl, lg, ls='--', color='#0072B2', lw=1.0)
        ax.plot(xl, lm, ls='--', color='#D55E00', lw=1.0)
        ax.axvline(d['cross'], color='0.25', ls='--', lw=0.9)
        if d['onset'] is not None:
            ax.axvline(d['onset'], color='0.25', ls=':', lw=0.9)
        ax.set_title(titles[n], pad=2)
        ax.set_xlim(min(xg + xm) - 0.03, max(xg + xm) + 0.03)
        ax.set_ylim(0.95, 4.55)
        ax.set_yticks([1, 2, 3, 4])
    for ax in axes[-1]:
        ax.set_xlabel(r'$\log_{10}$ parameters $P$')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$\log_{10}$ epochs')
    h = [Line2D([], [], color='#0072B2', marker='o', ms=2.8, lw=1.0, label=r'$T_{\mathrm{gen}}$ (task labels)'),
         Line2D([], [], color='#D55E00', marker='s', ms=2.8, lw=1.0, label=r'$T_{\mathrm{mem}}$ (random labels)'),
         Line2D([], [], color='0.25', ls='--', lw=0.9, label='measured crossover'),
         Line2D([], [], color='0.25', ls=':', lw=0.9, label='measured onset'),
         Line2D([], [], color='0.35', ls='--', lw=1.0, label='fitted law, same colour')]
    fig.legend(handles=h, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.035),
               handletextpad=0.5, columnspacing=1.4)
    fig.tight_layout(h_pad=1.4, w_pad=0.4)
    save(fig, 'f1_mechanism')


# ------------------------------------------------- F2 measured against the law
def f2():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7))
    for ax, key, pkey, delta, lab in (
            (axes[0], 'cross', 'pcross', DELTA_CROSS, 'crossover $P_{\\mathrm{cross}}$'),
            (axes[1], 'onset', 'ponset', DELTA_ONSET, 'grokking onset $P_{\\mathrm{onset}}$')):
        xs = np.array([5.10, 5.85])
        ax.fill_between(xs, xs + delta - TAU, xs + delta + TAU, color='0.85', lw=0, zorder=0)
        ax.plot(xs, xs + delta, color='0.15', lw=1.1, zorder=2)
        for g in GROUPS:
            src = P if g == 'prime' else {k: v for k, v in C.items() if v['group'] == g}
            pts = [v for v in src.values() if v[key] is not None]
            if not pts:
                continue
            sx = STYLE[g]
            lo = [v[key] - v[key + '_ci'][0] for v in pts]
            hi = [v[key + '_ci'][1] - v[key] for v in pts]
            ax.errorbar([v['L'] for v in pts], [v[key] for v in pts],
                        yerr=[lo, hi], fmt=sx['marker'], color=sx['color'],
                        ms=sx['ms'], lw=0.7, capsize=1.4, capthick=0.6, ls='none', zorder=3)
        ax.set_xlim(5.10, 5.85)
        ax.set_ylim(4.95, 6.00)
        ax.set_xlabel(r'law crossover $L(n)=\log_{10}P$ from $K=0.5\,n^2\log_2(n+2)$')
        ax.set_ylabel(r'measured $\log_{10}P$')
        ax.set_title(lab, pad=3)
    h = [Line2D([], [], ls='none', marker=STYLE[g]['marker'], color=STYLE[g]['color'],
                ms=STYLE[g]['ms'], label=STYLE[g]['label']) for g in GROUPS]
    h += [Line2D([], [], color='0.15', lw=1.1, label='prime prediction, $L(n)+\\delta$'),
          Line2D([], [], color='0.85', lw=5, label='$\\pm\\tau=0.176$')]
    fig.legend(handles=h, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.10),
               handletextpad=0.35, columnspacing=1.1)
    fig.tight_layout()
    save(fig, 'f2_against_law')


# --------------------------------------------------------- F3 attribution nulls
def f3():
    ns = sorted(C)
    rc = {n: C[n]['r_cross'] for n in ns}
    ro = {n: C[n]['r_onset'] for n in ns}
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.7), sharey='row')
    rng = np.random.RandomState(4)
    panels = [(axes[0][0], rc, 'r_cross', 'omega', lambda n: C[n]['omega'], 'distinct prime factors $\\omega(n)$'),
              (axes[0][1], rc, 'r_cross', 'z', lambda n: C[n]['z'], 'zero-divisor fraction $z(n)$'),
              (axes[1][0], ro, 'r_onset', 'omega', lambda n: C[n]['omega'], 'distinct prime factors $\\omega(n)$'),
              (axes[1][1], ro, 'r_onset', 'z', lambda n: C[n]['z'], 'zero-divisor fraction $z(n)$')]
    for ax, res, key, cov, f, xlab in panels:
        ax.axhspan(-TAU, TAU, color='0.88', lw=0, zorder=0)
        ax.axhline(0, color='0.35', lw=0.7, zorder=1)
        nn = [n for n in ns if res[n] is not None]
        xs = np.array([f(n) for n in nn], dtype=float)
        ys = np.array([res[n] for n in nn], dtype=float)
        jit = np.zeros(len(xs)) if cov == 'z' else rng.uniform(-0.12, 0.12, len(xs))
        for g in ('sqfree3', 'nsf', 'tierB'):
            m = np.array([C[n]['group'] == g for n in nn])
            if m.any():
                sx = STYLE[g]
                ax.plot(xs[m] + jit[m], ys[m], sx['marker'], color=sx['color'], ms=sx['ms'], ls='none', zorder=3)
        rho, p = perm_p(list(xs), list(ys))
        ax.text(0.03, 0.94, '$\\rho=%+.2f$, $p=%.3f$' % (rho, p), transform=ax.transAxes,
                va='top', fontsize=6.8)
        ax.set_ylim((-0.30, 0.10) if key == 'r_cross' else (-0.18, 0.74))
        ax.set_xlabel(xlab)
        if cov == 'omega':
            ax.set_xticks([1, 2, 3])
            ax.set_xlim(0.6, 3.4)
        else:
            ax.set_xlim(0.004, 0.041)
        ax.set_ylabel(('crossover' if key == 'r_cross' else 'onset') + ' residual $r$')
    fig.tight_layout()
    save(fig, 'f3_attribution')


# --------------------------------------------------------------- F4 the delay
def f4():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7))
    ax = axes[0]
    pn = sorted(P)
    cn = sorted(C)
    pdel = [P[n]['delay'] for n in pn]
    cdel = [C[n]['delay'] for n in cn if C[n]['delay'] is not None]
    ax.axhline(np.median(pdel), color='0.15', lw=1.0, ls='-')
    ax.axhline(np.median(cdel), color='0.15', lw=1.0, ls='--')
    ax.text(5.86, np.median(pdel) - 0.02, 'primes  %+.3f' % np.median(pdel), fontsize=6.4, ha='right', va='top')
    ax.text(5.86, np.median(cdel) + 0.02, 'composites  %+.3f' % np.median(cdel), fontsize=6.4, ha='right', va='bottom')
    for g in GROUPS:
        src = P if g == 'prime' else {k: v for k, v in C.items() if v['group'] == g}
        pts = [v for v in src.values() if v.get('delay') is not None]
        if not pts:
            continue
        sx = STYLE[g]
        ax.plot([v['n'] for v in pts], [v['delay'] for v in pts], sx['marker'], color=sx['color'],
                ms=sx['ms'], ls='none')
    ax.set_xlabel('modulus $n$')
    ax.set_ylabel(r'onset $-$ crossover  ($\log_{10}P$)')
    ax.set_xlim(94, 148)
    ax.set_ylim(-0.55, 0.33)

    ax = axes[1]
    cn = [n for n in cn if C[n]['onset'] is not None]
    xs = np.array([C[n]['cross'] for n in cn])
    ys = np.array([C[n]['onset'] for n in cn])
    lim = np.array([5.10, 5.90])
    ax.plot(lim, lim, color='0.6', lw=0.8, ls=':')
    ax.plot(lim, lim - 0.389, color='0.15', lw=1.0, ls='-')
    ax.plot(lim, lim - 0.176, color='0.15', lw=1.0, ls='--')
    for g in ('sqfree3', 'nsf', 'tierB'):
        m = [C[n]['group'] == g for n in cn]
        sx = STYLE[g]
        ax.plot(xs[m], ys[m], sx['marker'], color=sx['color'], ms=sx['ms'], ls='none')
    rho, p = perm_p(list(xs), list(ys))
    fit = ols(list(ys), [[v] for v in xs])
    ax.text(0.03, 0.96, '$\\rho=%+.2f$, $p=%.4f$\nslope $%+.2f$, $R^2=%.2f$' % (rho, p, fit['beta'][1], fit['r2']),
            transform=ax.transAxes, va='top', fontsize=6.6)
    ax.text(5.72, 5.72 - 0.389 + 0.015, 'primes $-0.389$', fontsize=6.2, rotation=38, ha='left', va='bottom')
    ax.text(5.56, 5.56 - 0.176 + 0.015, 'composites $-0.176$', fontsize=6.2, rotation=38, ha='left', va='bottom')
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel(r'measured crossover  $\log_{10}P$')
    ax.set_ylabel(r'measured onset  $\log_{10}P$')
    fig.tight_layout()
    save(fig, 'f4_delay')


if __name__ == '__main__':
    import os
    os.makedirs(OUT, exist_ok=True)
    f1(); f2(); f3(); f4()
