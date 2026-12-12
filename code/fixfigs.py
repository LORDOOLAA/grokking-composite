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
from matplotlib.patches import Rectangle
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
    cdel = [C[n]['delay'] for n in cn if C[n]['delay'] is not None]
    mp, mc = float(np.median(pdel)), float(np.median(cdel))

    ax = axes[0]
    ax.axhline(mp, color='0.15', lw=0.9, ls='-', zorder=1)
    ax.axhline(mc, color='0.15', lw=0.9, ls='--', zorder=1)
    for g in GROUPS:
        src = P if g == 'prime' else {k: v for k, v in C.items() if v['group'] == g}
        if not src:
            continue
        sx = STYLE[g]
        pts = [v for v in src.values() if v.get('delay') is not None]
        ax.plot([v['n'] for v in pts], [v['delay'] for v in pts],
                sx['marker'], color=sx['color'], ms=sx['ms'], ls='none', zorder=3)
    ax.text(94.5, mp - 0.015, 'primes  $%+.3f$' % mp, fontsize=6.2, ha='left', va='top')
    ax.text(94.5, mc + 0.015, 'composites  $%+.3f$' % mc, fontsize=6.2, ha='left', va='bottom')
    ax.set_xlabel('modulus $n$')
    ax.set_ylabel(r'onset $-$ crossover  ($\log_{10}P$)')
    ax.set_xlim(93, 149)
    ax.set_ylim(-0.57, 0.34)
    ax.set_xticks([100, 110, 120, 130, 140])
    ax.set_title('(a) onset minus crossover', fontsize=7.4, loc='left')

    ax = axes[1]
    cn = [n for n in cn if C[n]['r_onset'] is not None]
    xr = np.array([C[n]['r_cross'] for n in cn])
    yr = np.array([C[n]['r_onset'] for n in cn])
    lim = 0.3
    # The ordinate runs above the abscissa's range because the two largest onset residuals,
    # +0.547 (n=121) and +0.433 (n=138), sit above 0.3 and must stay visible: the panel is
    # the control computed on all sixteen, so clipping two of them would misstate it.
    ylim = (-lim, 0.60)
    ax.axhline(0.0, color='0.55', lw=0.7, zorder=1)
    ax.axvline(0.0, color='0.55', lw=0.7, zorder=1)
    ax.add_patch(Rectangle((-TAU, -TAU), 2 * TAU, 2 * TAU, fill=False, ec='0.55',
                           ls=(0, (4, 3)), lw=0.7, zorder=1))
    for g in ('sqfree3', 'tierB', 'nsf'):
        m = np.array([C[n]['group'] == g for n in cn])
        sx = STYLE[g]
        ax.plot(xr[m], yr[m], sx['marker'], color=sx['color'], ms=sx['ms'], ls='none', zorder=3)
    rho, p = perm_p(list(xr), list(yr))
    fit = ols(list(yr), [[v] for v in xr])
    ax.text(0.965, 0.96, '$\\rho_S=%+.2f$, $p=%.2f$\nslope $%+.2f$, $R^2=%.2f$'
            % (rho, p, fit['beta'][1], fit['r2']), transform=ax.transAxes, va='top', ha='right',
            fontsize=6.2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r'crossing residual $r_{\rm cross}$ (dex)')
    ax.set_ylabel(r'onset residual $r_{\rm onset}$ (dex)')
    ax.set_title('(b) no relation once $L(n)$ is removed', fontsize=7.4, loc='left')
    group_legend(fig, groups=('prime', 'sqfree3', 'tierB', 'nsf'), ncol=4)
    save(fig, 'f4_delay')


if __name__ == '__main__':
    f3()
    f4()
