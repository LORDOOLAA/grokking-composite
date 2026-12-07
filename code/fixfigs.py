import os
ROOT = os.environ.get('GC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data')
WORK = os.path.join(ROOT, 'work')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
_sys.path.insert(0, HERE)
"""Re-render F3 (shared group legend) and F4 (rebuilt layout) from figdata."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import makefigs as M

P, C, STYLE, TAU, GROUPS = M.P, M.C, M.STYLE, M.TAU, M.GROUPS
perm_p, ols, save = M.perm_p, M.ols, M.save


def group_legend(fig, groups=('sqfree3', 'tierB', 'nsf'), ncol=3):
    h = [Line2D([], [], color=STYLE[g]['color'], marker=STYLE[g]['marker'], ls='none',
                ms=STYLE[g]['ms'], label=STYLE[g]['label']) for g in groups]
    fig.legend(handles=h, loc='outside upper center', ncol=ncol, fontsize=6.4,
               frameon=False, handletextpad=0.35, columnspacing=1.4)


def f3():
    ns = sorted(C)
    rc = {n: C[n]['r_cross'] for n in ns}
    ro = {n: C[n]['r_onset'] for n in ns}
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.0), sharey='row', constrained_layout=True)
    rng = np.random.RandomState(4)
    panels = [(axes[0][0], rc, 'r_cross', 'omega', lambda n: C[n]['omega'], 'distinct prime factors $\\omega(n)$'),
              (axes[0][1], rc, 'r_cross', 'z', lambda n: C[n]['z'], 'zero-divisor fraction $z(n)$'),
              (axes[1][0], ro, 'r_onset', 'omega', lambda n: C[n]['omega'], 'distinct prime factors $\\omega(n)$'),
              (axes[1][1], ro, 'r_onset', 'z', lambda n: C[n]['z'], 'zero-divisor fraction $z(n)$')]
    for ax, res, key, cov, f, xlab in panels:
        ax.axhspan(-TAU, TAU, color='0.88', lw=0, zorder=0)
        ax.axhline(0, color='0.35', lw=0.7, zorder=1)
        xs = np.array([f(n) for n in ns], dtype=float)
        ys = np.array([res[n] for n in ns], dtype=float)
        jit = np.zeros(len(xs)) if cov == 'z' else rng.uniform(-0.12, 0.12, len(xs))
        for g in ('sqfree3', 'nsf', 'tierB'):
            m = np.array([C[n]['group'] == g for n in ns])
            if m.any():
                sx = STYLE[g]
                ax.plot(xs[m] + jit[m], ys[m], sx['marker'], color=sx['color'], ms=sx['ms'], ls='none', zorder=3)
        rho, p = perm_p(list(xs), list(ys))
        ax.text(0.03, 0.94, '$\\rho=%+.2f$, $p=%.3f$' % (rho, p), transform=ax.transAxes,
                va='top', fontsize=6.8)
        ax.set_ylim((-0.30, 0.20) if key == 'r_cross' else (-0.18, 0.74))
        ax.set_xlabel(xlab)
        if cov == 'omega':
            ax.set_xticks([1, 2, 3])
            ax.set_xlim(0.6, 3.4)
        else:
            ax.set_xlim(0.004, 0.041)
        ax.set_ylabel(('crossover' if key == 'r_cross' else 'onset') + ' residual $r$')
    group_legend(fig)
    save(fig, 'f3_attribution')


def f4():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), constrained_layout=True)
    pn, cn = sorted(P), sorted(C)
    pdel = [P[n]['delay'] for n in pn]
    cdel = [C[n]['delay'] for n in cn]
    mp, mc = float(np.median(pdel)), float(np.median(cdel))

    ax = axes[0]
    ax.axhline(mp, color='0.15', lw=0.9, ls='-', zorder=1)
    ax.axhline(mc, color='0.15', lw=0.9, ls='--', zorder=1)
    for g in GROUPS:
        src = P if g == 'prime' else {k: v for k, v in C.items() if v['group'] == g}
        if not src:
            continue
        sx = STYLE[g]
        ax.plot([v['n'] for v in src.values()], [v['delay'] for v in src.values()],
                sx['marker'], color=sx['color'], ms=sx['ms'], ls='none', zorder=3)
    ax.text(94.5, mp - 0.015, 'primes  $%+.3f$' % mp, fontsize=6.2, ha='left', va='top')
    ax.text(94.5, mc + 0.015, 'composites  $%+.3f$' % mc, fontsize=6.2, ha='left', va='bottom')
    ax.set_xlabel('modulus $n$')
    ax.set_ylabel(r'onset $-$ crossover  ($\log_{10}P$)')
    ax.set_xlim(93, 149)
    ax.set_ylim(-0.57, 0.34)
    ax.set_xticks([100, 110, 120, 130, 140])
    ax.set_title('(a) delay per modulus', fontsize=7.4, loc='left')

    ax = axes[1]
    xs = np.array([C[n]['cross'] for n in cn])
    ys = np.array([C[n]['onset'] for n in cn])
    lim = np.array([5.08, 5.92])
    ax.plot(lim, lim, color='0.65', lw=0.8, ls=':', zorder=1)
    ax.plot(lim, lim - 0.389, color='0.15', lw=0.9, ls='-', zorder=1)
    ax.plot(lim, lim - 0.166, color='0.15', lw=0.9, ls='--', zorder=1)
    for g in ('sqfree3', 'nsf', 'tierB'):
        m = np.array([C[n]['group'] == g for n in cn])
        sx = STYLE[g]
        ax.plot(xs[m], ys[m], sx['marker'], color=sx['color'], ms=sx['ms'], ls='none', zorder=3)
    rho, p = perm_p(list(xs), list(ys))
    fit = ols(list(ys), [[v] for v in xs])
    ax.text(0.035, 0.965, '$\\rho=%+.2f$, $p=%.4f$\nslope $%+.2f$, $R^2=%.2f$'
            % (rho, p, fit['beta'][1], fit['r2']), transform=ax.transAxes, va='top', ha='left',
            fontsize=6.2, bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.6))
    ax.plot([], [], color='0.65', lw=0.8, ls=':', label='onset $=$ crossover')
    ax.plot([], [], color='0.15', lw=0.9, ls='-', label='primes  $-0.389$')
    ax.plot([], [], color='0.15', lw=0.9, ls='--', label='composites  $-0.166$')
    ax.legend(loc='lower right', fontsize=5.9, frameon=True, framealpha=0.92, borderpad=0.3,
              labelspacing=0.25, handlelength=1.9, handletextpad=0.5)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel(r'crossover  $\log_{10}P$')
    ax.set_ylabel(r'onset  $\log_{10}P$')
    ax.set_title('(b) onset tracks crossover', fontsize=7.4, loc='left')
    group_legend(fig, groups=('prime', 'sqfree3', 'tierB', 'nsf'), ncol=4)
    save(fig, 'f4_delay')


if __name__ == '__main__':
    f3()
    f4()
