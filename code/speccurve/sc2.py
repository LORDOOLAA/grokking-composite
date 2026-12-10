import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MOD = [98,100,105,106,108,110,114,117,119,121,125,130,134,135,138,143]
R = np.load('R.npy')
MASK = np.load('MASK.npy')
specs = json.load(open('specs.json'))
K = 4000
rng = np.random.RandomState(20261208)
S = rng.choice([-1.0, 1.0], size=(K,16))
AXES = [('thr','threshold rule',['prereg','val99','median','strict','smooth']),
        ('win','fit window',['full','narrow','lower']),
        ('rule','seed rule',['all','nocens','min8']),
        ('base','prime baseline',['prereg','reest']),
        ('agg','aggregation',['mean','median','sign','ncov'])]

def stat(Rm, agg):
    Rm = np.atleast_2d(Rm)
    if agg == 'mean':   return Rm.mean(1)
    if agg == 'median': return np.median(Rm,1)
    if agg == 'sign':   return (Rm>0).mean(1) - 0.5
    x = np.array(MOD,float); X = np.c_[np.ones_like(x), x]
    return np.linalg.lstsq(X, Rm.T, rcond=None)[0][0]

def pv(x): return float((1+np.sum(x))/(1+len(x)))

def analyse(idx):
    n = len(idx)
    est = np.zeros(n); en = np.zeros((K,n))
    for j,i in enumerate(idx):
        ag = specs[i]['agg']
        est[j] = stat(R[i][None,:], ag)[0]
        en[:,j] = stat(R[i][None,:]*S, ag)
    sd = en.std(0); sd[sd<=0] = 1e-12
    z = est/sd; zn = en/sd
    T = float(z.max()); Tn = zn.max(1)
    honest = pv(Tn >= T)
    raw = np.array([pv(zn[:,j] >= z[j]) for j in range(n)])
    adj = np.array([pv(Tn >= z[j]) for j in range(n)])
    hold = (raw < 0.05) & (est > 0)
    C = np.corrcoef(en, rowvar=False)
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)
    meff = float(ev.sum()**2/(ev**2).sum())
    dex = np.array([specs[i]['agg'] != 'sign' for i in idx])
    out = dict(n=n, holds=int(hold.sum()), share=float(hold.mean()),
               median_dex=float(np.median(est[dex])),
               iqr_dex=[float(np.percentile(est[dex],25)), float(np.percentile(est[dex],75))],
               n_dex=int(dex.sum()), honest_p=honest, m_eff=meff)
    pri = [j for j,i in enumerate(idx)
           if (specs[i]['thr'],specs[i]['win'],specs[i]['rule'],specs[i]['base'],specs[i]['agg'])
              == ('prereg','full','all','prereg','mean')]
    if pri:
        j = pri[0]
        out['primary'] = dict(est=float(est[j]), raw_p=float(raw[j]), adj_p=float(adj[j]),
                              nimp=specs[idx[j]]['nimp'])
    return out, est, raw, hold, dex

ALL = list(range(len(specs)))
ID  = [i for i in ALL if specs[i]['nimp'] == 0]
full, est_f, raw_f, hold_f, dex_f = analyse(ALL)
ident, est_i, raw_i, hold_i, dex_i = analyse(ID)

# --- substitution counts quoted in the specification-curve paragraph of Section 4.6 ---
_ncell = int(MASK.size)
_nsub = int(MASK.sum())
_per = MASK.sum(1)
_nhold = int(hold_f.sum())
_nhold_sub = int((hold_f & (_per > 0)).sum())
_nallsub = int((_per == MASK.shape[1]).sum())
_nallsub_hold = int((hold_f & (_per == MASK.shape[1])).sum())
print('\n=== substitution counts (quoted in the text)')
print('cells: %d of %d substituted (%.0f%%)' % (_nsub, _ncell, 100.0 * _nsub / _ncell))
print('median residual: %+.3f dex substituted, %+.3f dex measured'
      % (float(np.median(R[MASK])), float(np.median(R[~MASK]))))
print('holds: %d of %d specifications; of those substituting at least one modulus: %d of %d'
      % (_nhold, len(hold_f), _nhold_sub, int((_per > 0).sum())))
print('substituting all sixteen: %d; of those hold %d (%.2f)'
      % (_nallsub, _nallsub_hold, (float(hold_f[_per == MASK.shape[1]].mean()) if _nallsub else float('nan'))))
print('no substitution (identified only): %d; of those hold %d'
      % (int((_per == 0).sum()), int((hold_f & (_per == 0)).sum())))

print(json.dumps(dict(all_360=full, identified_only=ident), indent=1))

# per-level table, both populations
rows = []
for key,label,levs in AXES:
    for l in levs:
        f = [i for i in ALL if specs[i][key] == l]
        i0 = [i for i in f if specs[i]['nimp'] == 0]
        sf = float(np.mean([1.0 if (raw_f[ALL.index(i)] < 0.05 and est_f[ALL.index(i)] > 0) else 0.0 for i in f]))
        si = None
        if i0:
            si = float(np.mean([1.0 if (raw_i[ID.index(i)] < 0.05 and est_i[ID.index(i)] > 0) else 0.0 for i in i0]))
        rows.append((label, l, len(f), sf, len(i0), si))
with open('tab_levels.tex','w') as fh:
    for label,l,nf,sf,n0,s0 in rows:
        def cell(nn): return '--' if nn == 0 else ('%d (thin)' % nn if nn < 10 else '%d' % nn)
        def sh(nn,ss): return '--' if (nn == 0 or nn < 10) else '%.2f' % ss
        fh.write('%s & %s & %s & %s & %s & %s \\\\\n' % (label,l,cell(nf),sh(nf,sf),cell(n0),sh(n0,s0)))
print('levels table written')

# figure: appendix version
sel = np.array([i for i in ALL if specs[i]['agg'] != 'sign'])
order = sel[np.argsort(est_f[sel])]
fig,(ax1,ax2) = plt.subplots(2,1, figsize=(7.2,8.2), height_ratios=[1.0,1.25], gridspec_kw=dict(hspace=0.42))
x = np.arange(len(order))
cols = ['#1f4e79' if (raw_f[i] < 0.05 and est_f[i] > 0) else ('#a33' if raw_f[i] < 0.05 else '#b8b8b8') for i in order]
ax1.axhline(0, color='k', lw=0.8)
for tv in (0.176,-0.176): ax1.axhline(tv, color='0.45', lw=0.8, ls=':')
ax1.scatter(x, est_f[order], c=cols, s=9, lw=0)
pri = ALL.index([i for i in ALL if (specs[i]['thr'],specs[i]['win'],specs[i]['rule'],specs[i]['base'],specs[i]['agg'])==('prereg','full','all','prereg','mean')][0])
pi = int(np.where(order == pri)[0][0])
ax1.scatter([pi],[est_f[pri]], marker='*', s=160, facecolor='none', edgecolor='#c05000', lw=1.3, zorder=5)
ax1.set_ylabel('onset estimate  $\\hat{L}_{\\rm onset}-L(n)-\\delta$  (dex)')
ax1.set_xlabel('specification (sorted by onset estimate), dex aggregations only')
ax1.set_title('(a) onset estimate under the %d dex-aggregation specifications' % len(order), fontsize=9.5, loc='left')
ax1.text(0.015,0.975,'filled dark: holds (one-sided $p<0.05$, residual $>0$)\n'
         'filled red: significant in the wrong direction (none)\n'
         'open grey: not significant;  star: pre-registered;  dotted: $\\pm\\tau$',
         transform=ax1.transAxes, ha='left', va='top', fontsize=6.8, color='#333',
         bbox=dict(fc='white', ec='none', alpha=0.85, pad=2.0))
ax1.tick_params(labelsize=7)
for sp in ('top','right'): ax1.spines[sp].set_visible(False)
y = np.arange(len(rows))[::-1]
labs = []
for (label,l,nf,sf,n0,s0),yy in zip(rows,y):
    ax2.scatter([sf],[yy], s=26, marker='o', facecolor='#1f4e79', lw=0, zorder=3)
    if s0 is not None: ax2.scatter([s0],[yy], s=26, marker='s', facecolor='none', edgecolor='#c05000', lw=1.1, zorder=3)
    ax2.annotate('%d' % nf, xy=(1.02, yy), xycoords=('axes fraction','data'), fontsize=6.5,
                 va='center', ha='left', color='#1f4e79', annotation_clip=False)
    ax2.annotate(('%d' % n0) if n0 else '0', xy=(1.10, yy), xycoords=('axes fraction','data'),
                 fontsize=6.5, va='center', ha='left', color='#c05000', annotation_clip=False)
    labs.append(label + ': ' + l if l == [lv for k,lb,lvs in AXES if lb == label for lv in lvs][0] else l)
ax2.set_yticks(y); ax2.set_yticklabels(labs, fontsize=6.5)
ax2.set_xlim(0,1); ax2.set_xticks([0,0.2,0.4,0.6,0.8,1.0]); ax2.set_xlabel('share of specifications that hold')
ax2.set_title('(b) share holding by level;  n printed (blue: all 360, orange: identified only)', fontsize=9.5, loc='left')
ax2.tick_params(labelsize=7)
for sp in ('top','right'): ax2.spines[sp].set_visible(False)
OUTPNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'paper', 'fig',
                  'speccurve.png')
fig.savefig(OUTPNG, dpi=200, bbox_inches='tight')
print('figure written')


# Table 9: identified against substituted mean residual in every partially substituted cell
cells = {}
for i,sp in enumerate(specs):
    if sp['base'] != 'prereg' or sp['agg'] != 'mean':
        continue
    m = MASK[i]
    if m.sum() == 0 or m.sum() == len(m):
        continue
    cells.setdefault((sp['thr'], sp['win']), (int(m.sum()), float(R[i][~m].mean()), float(R[i][m].mean())))
with open('tab_oneway.tex','w') as fh:
    for (thr,win),(k,mi,ms) in sorted(cells.items(), key=lambda kv: (kv[1][0], kv[0])):
        fh.write('%s & %s & %d & $%+.2f$ & $%+.2f$ \\\\\n' % (thr, win, k, mi, ms))
print('one-way table written', len(cells), 'cells')

json.dump(dict(all_360=full, identified_only=ident,
               levels=[dict(axis=r[0],level=r[1],n_full=r[2],share_full=r[3],n_id=r[4],share_id=r[5]) for r in rows],
               one_way=[dict(threshold_rule=k[0],fit_window=k[1],substituted=v[0],
                             identified_mean=v[1],substituted_mean=v[2]) for k,v in sorted(cells.items(), key=lambda kv:(kv[1][0],kv[0]))]),
          open('curve_out.json','w'), indent=1)
