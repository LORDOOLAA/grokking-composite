import json, math, statistics as st
import numpy as np
from collections import defaultdict
from scipy import stats as sstats

LEDB = '../../data/ledger_stageD.jsonl'
LEDA = '../../data/ledger_stageA.jsonl'
MOD = [98,100,105,106,108,110,114,117,119,121,125,130,134,135,138,143]
PR = [97,113,127,139]

def K(n): return 0.5*n*n*math.log2(n+2)
logA,a,b,logB,gam,C = math.log10(8.02e8),-0.452,1.11,math.log10(2.94),15.5,0.784933
LOG10 = math.log(10)
def f(lp,n): return logB + gam*K(n)/(C*10**lp)/LOG10 - (logA + a*math.log10(n) - b*lp)
def Lof(n):
    prev = f(0.0,n); x = 0.0
    while x < 9:
        x += 0.0002; cur = f(x,n)
        if prev > 0 and cur <= 0: return x
        prev = cur
L = {n: Lof(n) for n in MOD+PR}
def log10P(n,d): return math.log10(32*d*d + (2*n+9)*d)

def load(p):
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for line in open(p):
        line = line.strip()
        if not line: continue
        r = json.loads(line)
        if r.get('status') != 'ok' or r.get('op') != '*': continue
        out[r['n']][r['dim']][r['kind']][r['seed']] = r
    return out

DATA = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
for src in (load(LEDB), load(LEDA)):
    for n,v in src.items():
        for d,kd in v.items():
            for kind,sd in kd.items():
                DATA[n][d][kind].update(sd)

def seeds(n,d,rule):
    t = DATA[n][d].get('task',{}); q = DATA[n][d].get('rand',{})
    rows = []
    for s in sorted(t):
        r = t[s]
        ev98, et99, ev99, fv = r.get('e_val98'), r.get('e_train99'), r.get('e_val99'), r.get('final_val')
        qq = q.get(s,{})
        esat = qq.get('e_sat') if qq.get('saturated') else None
        if ev98 is None:
            if rule == 'all': dly = 0.0
            else: continue
        else:
            dly = 0.0 if et99 is None else max(0.0, ev98 - et99)
        rows.append(dict(delay=dly, ev99=ev99, fv=fv,
                         matched=(None if (ev99 is None or esat is None) else ev99-esat)))
    if rule == 'min8' and len(rows) < 8: return None
    return rows or None

def window(n,win):
    dims = sorted(DATA[n])
    if win == 'full': return dims
    if win == 'narrow': return [d for d in dims if abs(log10P(n,d)-L[n]) <= 0.25]
    return [d for d in dims if log10P(n,d) <= L[n]+0.30]

def rlc(xs,ys,lam=0.05):
    x = np.asarray(xs,float); y = np.asarray(ys,float)
    if len(set(y)) < 2: return None
    mu,sd = x.mean(), x.std() or 1.0
    z = np.c_[np.ones_like(x),(x-mu)/sd]; w = np.zeros(2)
    for _ in range(100):
        p = 1/(1+np.exp(-z@w)); W = np.clip(p*(1-p),1e-9,None)
        step = np.linalg.solve(z.T@(W[:,None]*z)+lam*np.eye(2), z.T@(y-p)-lam*w)
        w = w + step
        if np.max(np.abs(step)) < 1e-10: break
    g = np.linspace(x.min(),x.max(),400)
    p = 1/(1+np.exp(-(np.c_[np.ones_like(g),(g-mu)/sd]@w)))
    for i in range(len(g)-1):
        if (p[i]-0.5)*(p[i+1]-0.5) <= 0 and p[i] != p[i+1]:
            return g[i] + (g[i+1]-g[i])*(0.5-p[i])/(p[i+1]-p[i])
    return None

def onset(n,thr,win,rule):
    dims = window(n,win)
    if thr == 'prereg':
        pz = False
        for d in dims:
            rows = seeds(n,d,rule)
            if rows is None: continue
            pos = [r['delay'] > 0 for r in rows]
            if all(pos) and pz: return log10P(n,d)
            if not all(pos): pz = True
        return None
    if thr == 'strict':
        fl = []
        for d in dims:
            rows = seeds(n,d,rule)
            fl.append(None if rows is None else all(r['delay'] > 0 for r in rows))
        for i,d in enumerate(dims):
            if fl[i] and all(x for x in fl[i:]): return log10P(n,d)
        return None
    if thr == 'val99':
        for d in dims:
            rows = seeds(n,d,rule)
            if rows is None: continue
            fvs = [r['fv'] for r in rows if r['fv'] is not None]
            if len(fvs) == len(rows) and min(fvs) >= 0.99: return log10P(n,d)
        return None
    if thr == 'median':
        pts = []
        for d in dims:
            rows = seeds(n,d,rule)
            if rows is None: continue
            ms = [r['matched'] for r in rows if r['matched'] is not None]
            if len(ms) >= 2: pts.append((log10P(n,d), st.median(ms)))
        pts.sort()
        for (x0,y0),(x1,y1) in zip(pts,pts[1:]):
            if y0 > 0 and y1 <= 0: return x0 + (x1-x0)*y0/(y0-y1)
        return None
    if thr == 'smooth':
        xs,ys = [],[]
        for d in dims:
            rows = seeds(n,d,rule)
            if rows is None: continue
            for r in rows:
                xs.append(log10P(n,d)); ys.append(1.0 if r['delay'] > 0 else 0.0)
        return rlc(xs,ys) if len(set(ys)) > 1 else None
    raise ValueError(thr)

THR = ['prereg','val99','median','strict','smooth']
WIN = ['full','narrow','lower']
RULE = ['all','nocens','min8']
BASE = ['prereg','reest']
AGG = ['mean','median','sign','ncov']

ONSET = {}
for thr in THR:
    for win in WIN:
        for rule in RULE:
            for n in MOD+PR:
                ONSET[(thr,win,rule,n)] = onset(n,thr,win,rule)

def pfast(R,agg):
    R = np.atleast_2d(R); k = R.shape[1]
    if agg == 'mean':
        m = R.mean(1); s = R.std(1,ddof=1)
        t = np.divide(m, s/np.sqrt(k), out=np.zeros_like(m), where=s>0)
        return m, sstats.t.sf(t,k-1)
    if agg == 'median':
        m = np.median(R,1); kp = (R>0).sum(1)
        return m, sstats.binom.sf(kp-1,k,0.5)
    if agg == 'sign':
        kp = (R>0).sum(1); return np.median(R,1), sstats.binom.sf(kp-1,k,0.5)
    if agg == 'ncov':
        x = np.array(MOD,float); X = np.c_[np.ones_like(x),x]
        beta = np.linalg.lstsq(X,R.T,rcond=None)[0]
        resid = R.T - X@beta; dof = k-2
        s2 = (resid**2).sum(0)/dof
        se = np.sqrt(s2*np.linalg.inv(X.T@X)[0,0])
        t = np.divide(beta[0], se, out=np.zeros_like(beta[0]), where=se>0)
        return beta[0], sstats.t.sf(t,dof)
    raise ValueError(agg)

specs = []; R = []; MASK = []
for thr in THR:
    for win in WIN:
        for rule in RULE:
            comp = {n: ONSET[(thr,win,rule,n)] for n in MOD}
            prim = {n: ONSET[(thr,win,rule,n)] for n in PR}
            nimp = sum(1 for n in MOD if comp[n] is None)
            npimp = sum(1 for n in PR if prim[n] is None)
            top = {n: max(log10P(n,d) for d in window(n,win)) for n in MOD+PR}
            cf = {n: (comp[n] if comp[n] is not None else top[n]) for n in MOD}
            pf = {n: (prim[n] if prim[n] is not None else top[n]) for n in PR}
            for base in BASE:
                delta = -0.209 if base == 'prereg' else float(np.median([pf[n]-L[n] for n in PR]))
                for ag in AGG:
                    res = np.array([cf[n]-L[n]-delta for n in MOD])
                    specs.append(dict(thr=thr,win=win,rule=rule,base=base,agg=ag,
                                      delta=delta,nimp=nimp,npimp=npimp))
                    R.append(res); MASK.append([comp[n] is None for n in MOD])
R = np.array(R)
print('specs', R.shape)
est = np.zeros(len(specs)); p = np.zeros(len(specs))
for ag in AGG:
    idx = [i for i,s in enumerate(specs) if s['agg'] == ag]
    e,pp = pfast(R[idx],ag); est[idx] = e; p[idx] = pp
for i,s in enumerate(specs):
    s['est'] = float(est[i]); s['p'] = float(p[i])
sig = p < 0.05; hold = sig & (est > 0)
np.save('R.npy', R); np.save('MASK.npy', np.array(MASK))
json.dump(specs, open('specs.json','w'))
print('wrote specs.json, R.npy and MASK.npy; run sc2.py for every reported number and the figure')
