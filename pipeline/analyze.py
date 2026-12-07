"""Analyse a ledger.jsonl. Standard library only.

Definitions follow Song & Ye (arXiv 2605.09724 v3), Sections 3.3 and Appendix B:
  T_mem(P)  mean over seeds of the first epoch online train acc >= 99% on random labels
            (censored runs excluded, cap never substituted)
  T_gen(P)  mean over seeds of the first epoch validation acc >= 99% on the task
  delay_s   max(0, E_val98 - E_train99)
  cell min  any seed with delay 0 -> 0 (identified); all seeds positive -> min (identified);
            otherwise unresolved
  onset     first width with identified positive cell minimum, all smaller widths identified zero.
            A positive minimum at the narrowest width is left-censored (not an onset).
  cross     smallest-P root where log T_mem - log T_gen goes from >0 to <=0, linear in
            (log10 P, log10 T) between measured widths.

Usage: python analyze.py --ledger results/gate1/ledger.jsonl [--op /] [--json out.json] [--verdict gate1]
"""
import argparse, json, math, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import law

TOL_PASS = math.log10(1.5)      # 0.176: the stated gate-1 tolerance (factor 1.5)
TOL_FAIL = 0.30                 # beyond this is a failure; between is inconclusive


def load(ledger):
    recs = {}
    for line in Path(ledger).read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get('status') == 'ok':
            recs[r['run_id']] = r
    return list(recs.values())


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def cells(recs, n, op):
    by = defaultdict(lambda: dict(task={}, rand={}))
    for r in recs:
        if r['n'] == n and r['op'] == op:
            by[r['dim']][r['kind']][r['seed']] = r
    out = {}
    for dim, d in sorted(by.items()):
        t, m = d['task'], d['rand']
        gen = [r['e_val99'] for r in t.values() if r.get('e_val99')]
        mem = [r['e_sat'] for r in m.values() if r.get('saturated') and r.get('e_sat')]
        delays, unres, zeros = [], 0, 0
        for r in t.values():
            ev, et = r.get('e_val98'), r.get('e_train99')
            if ev is None:
                unres += 1                      # validation never reached 98%: censored
            elif et is None:
                zeros += 1                      # val reached before train ever did: zero delay
            else:
                dl = max(0, ev - et)
                if dl == 0: zeros += 1
                delays.append(dl)
        pos = [x for x in delays if x > 0]
        if zeros or any(x == 0 for x in delays):
            cmin, ident = 0, True
        elif t and unres == 0 and pos:
            cmin, ident = min(pos), True
        else:
            cmin, ident = None, False
        out[dim] = dict(dim=dim, P=law.params(dim, n), n_task=len(t), n_rand=len(m),
                        Tgen=mean(gen), n_gen_obs=len(gen), Tmem=mean(mem), n_mem_obs=len(mem),
                        min_delay=cmin, identified=ident, unresolved_seeds=unres,
                        pos_seeds=len(pos), zero_seeds=len(delays) - len(pos) + (zeros - sum(1 for x in delays if x == 0)),
                        mean_delay=mean(delays))
    return out


def crossing(cs):
    pts = [(math.log10(c['P']), math.log10(c['Tmem']) - math.log10(c['Tgen']))
           for c in cs.values() if c['Tmem'] and c['Tgen']]
    pts.sort()
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 > 0 and y1 <= 0:
            return x0 + (x1 - x0) * y0 / (y0 - y1)
    return None


def onset(cs):
    ds = sorted(cs)
    for i, d in enumerate(ds):
        c = cs[d]
        if c['identified'] and c['min_delay'] and c['min_delay'] > 0:
            if i == 0:
                return None, 'left-censored (positive minimum at narrowest width)'
            if all(cs[e]['identified'] and cs[e]['min_delay'] == 0 for e in ds[:i]):
                return math.log10(c['P']), 'ok'
            return None, 'unresolved (a smaller width is not identified as zero-delay)'
    return None, 'no positive identified minimum on the grid'


def onset_lenient(cs):
    """Secondary reading, declared before data: ignore a prefix of cells that are NOT identified
    (all-censored underfit widths) below the first cell identified as zero-delay. Everything else is the strict rule."""
    ds = sorted(cs)
    first_zero = next((i for i, d in enumerate(ds) if cs[d]['identified'] and cs[d]['min_delay'] == 0), None)
    if first_zero is None:
        return None, 'no zero-delay cell identified'
    sub = {d: cs[d] for d in ds[first_zero:]}
    for i, d in enumerate(sorted(sub)):
        c = sub[d]
        if c['identified'] and c['min_delay'] and c['min_delay'] > 0:
            if all(sub[e]['identified'] and sub[e]['min_delay'] == 0 for e in sorted(sub)[:i]):
                return math.log10(c['P']), 'ok (lenient: underfit prefix ignored)'
            return None, 'unresolved even leniently'
    return None, 'no positive identified minimum on the grid'


def crossing_min_seeds(cs, k=8):
    sub = {d: c for d, c in cs.items() if c['n_gen_obs'] >= k and c['n_mem_obs'] >= k}
    return crossing(sub)


def coverage(recs, stage_plan):
    have = {r['run_id'] for r in recs}
    import runner
    missing = [runner.run_id(r) for r in stage_plan if runner.run_id(r) not in have]
    return missing


def table(n, cs):
    lines = ['n=%d  (tasks/rand seeds, observed counts)' % n,
             ' dim      P    Tgen(obs)   Tmem(obs)  minDelay  pos/unres  meanDelay']
    for c in cs.values():
        f = lambda v: '   -   ' if v is None else '%8.1f' % v
        lines.append('%4d %8d  %s(%2d) %s(%2d)  %8s  %2d/%2d   %s' % (
            c['dim'], c['P'], f(c['Tgen']), c['n_gen_obs'], f(c['Tmem']), c['n_mem_obs'],
            '?' if c['min_delay'] is None else c['min_delay'], c['pos_seeds'],
            c['unresolved_seeds'], f(c['mean_delay'])))
    return '\n'.join(lines)


def analyse(recs, ns, op):
    res = {}
    for n in ns:
        cs = cells(recs, n, op)
        if not cs:
            continue
        cr = crossing(cs)
        on, why = onset(cs)
        lon, lwhy = onset_lenient(cs)
        cr8 = crossing_min_seeds(cs)
        lc = law.log10_cross_law(n, op)
        res[n] = dict(cells=cs, cross_meas=cr, onset_meas=on, onset_status=why,
                      onset_lenient=lon, onset_lenient_status=lwhy, cross_min8=cr8,
                      n_cells_partial_gen=sum(1 for c in cs.values() if 0 < c['n_gen_obs'] < c['n_task']),
                      n_cells_partial_mem=sum(1 for c in cs.values() if 0 < c['n_mem_obs'] < c['n_rand']),
                      cross_law=lc, onset_ref=None if lc is None else lc + law.PAPER_MEDIAN_LOG_RESIDUAL)
    return res


def gate1_verdict(res, primes=(97, 113, 139)):
    rows, worst, problems, problems_soft = [], 0.0, [], []
    for n in primes:
        r = res.get(n)
        if not r:
            problems.append('p=%d: no data' % n); continue
        onset_used, note = r['onset_meas'], r['onset_status']
        if onset_used is None and r.get('onset_lenient') is not None:
            onset_used, note = r['onset_lenient'], 'LENIENT RULE USED: ' + r['onset_lenient_status']
        if note.startswith('LENIENT'):
            problems_soft.append('p=%d: strict onset rule unresolved; lenient rule used (all-censored underfit widths below first zero-delay cell ignored)' % n)
        r = dict(r, onset_meas=onset_used, onset_status=note)
        row = dict(n=n, cross_law=r['cross_law'], cross_meas=r['cross_meas'], cross_min8=r.get('cross_min8'),
                   onset_ref=r['onset_ref'], onset_meas=r['onset_meas'], onset_status=r['onset_status'])
        if r['cross_meas'] is not None and r.get('cross_min8') is not None and abs(r['cross_meas'] - r['cross_min8']) > 0.05:
            problems_soft.append('p=%d: crossing moves by %.3f when cells with <8 observed seeds are dropped (censoring sensitivity)' % (n, r['cross_min8'] - r['cross_meas']))
        if r['cross_meas'] is None: problems.append('p=%d: crossing not identified' % n)
        else:
            row['cross_dev'] = r['cross_meas'] - r['cross_law']; worst = max(worst, abs(row['cross_dev']))
        if r['onset_meas'] is None: problems.append('p=%d: onset not identified: %s' % (n, r['onset_status']))
        else:
            row['onset_dev'] = r['onset_meas'] - r['onset_ref']; worst = max(worst, abs(row['onset_dev']))
        if r['onset_meas'] is not None and r['cross_meas'] is not None:
            row['offset_meas'] = r['onset_meas'] - r['cross_meas']
        rows.append(row)
    ons = [row['onset_meas'] for row in rows if row['onset_meas'] is not None]
    order_ok = len(ons) == len(primes) and ons == sorted(ons) and len(set(ons)) == len(ons)
    if problems:
        verdict = 'INCOMPLETE'
    elif worst <= TOL_PASS and order_ok:
        verdict = 'PASS'
    elif worst <= TOL_FAIL and order_ok:
        verdict = 'INCONCLUSIVE'
    else:
        verdict = 'FAIL'
    return dict(verdict=verdict, worst_abs_dev_log10=worst, tol_pass=TOL_PASS, tol_fail=TOL_FAIL,
                onset_order_ok=order_ok, problems=problems, flags=problems_soft, rows=rows)


PREREG_COMMIT = '0f4af06'
PREREG_TIME = '2026-12-05T08:48:25Z'


def median(xs):
    xs = sorted(xs); k = len(xs)
    return xs[k // 2] if k % 2 else (xs[k // 2 - 1] + xs[k // 2]) / 2


def sd(xs):
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def stageA_baseline(res, primes=(97, 113, 127, 139)):
    rows, problems, flags = [], [], []
    for n in primes:
        r = res.get(n)
        if not r:
            problems.append('n=%d: no data' % n); continue
        on, note = r['onset_meas'], r['onset_status']
        if on is None and r.get('onset_lenient') is not None:
            on, note = r['onset_lenient'], 'LENIENT RULE USED: ' + r['onset_lenient_status']
            flags.append('n=%d: strict onset rule unresolved; lenient rule used' % n)
        if r['cross_meas'] is None: problems.append('n=%d: crossover not identified' % n)
        if on is None: problems.append('n=%d: onset not identified: %s' % (n, r['onset_status']))
        if r['cross_meas'] is not None and r.get('cross_min8') is not None and abs(r['cross_meas'] - r['cross_min8']) > 0.05:
            flags.append('n=%d: crossover moves %.3f when cells with <8 observed seeds are dropped' % (n, r['cross_min8'] - r['cross_meas']))
        L = r['cross_law']
        rows.append(dict(n=n, L=L, cross=r['cross_meas'], onset=on,
                         rc=None if r['cross_meas'] is None else r['cross_meas'] - L,
                         ro=None if on is None else on - L, onset_status=note))
    out = dict(rows=rows, problems=problems, flags=flags, complete=not problems)
    if not problems:
        rc = [x['rc'] for x in rows]; ro = [x['ro'] for x in rows]
        out.update(delta_cross=median(rc), delta_onset=median(ro), sigma_cross=sd(rc), sigma_onset=sd(ro),
                   tau_cross=max(TOL_PASS, 2 * sd(rc)), tau_onset=max(TOL_PASS, 2 * sd(ro)))
    return out


def baseline_md(b, n_missing):
    f = lambda v: 'n/a' if v is None else '%+.3f' % v
    g = lambda v: 'n/a' if v is None else '%.3f' % v
    L = ['# Stage A baseline: multiplication modulo prime n', '',
         'DRAFT generated by analyze.py --verdict stageA from the ledger. Not yet committed.',
         'Pre-registration: predictions.md, commit %s, %s. https://github.com/LORDOOLAA/grokking-composite' % (PREREG_COMMIT, PREREG_TIME), '',
         '| n | L(n) | cross measured | cross - L | onset measured | onset - L |', '|---|---|---|---|---|---|']
    for r in b['rows']:
        L.append('| %d | %s | %s | %s | %s | %s |' % (r['n'], g(r['L']), g(r['cross']), f(r['rc']), g(r['onset']), f(r['ro'])))
    L.append('')
    if b['complete']:
        L += ['delta_cross = %+.3f (median of 4)' % b['delta_cross'], 'delta_onset = %+.3f (median of 4)' % b['delta_onset'],
              'sigma_prime (crossover) = %.3f, sigma_prime (onset) = %.3f (SD, n-1)' % (b['sigma_cross'], b['sigma_onset']),
              'tau (crossover) = %.3f, tau (onset) = %.3f (= max(0.176, 2 x sigma_prime), rule 1 of predictions.md)' % (b['tau_cross'], b['tau_onset'])]
    else:
        L += ['INCOMPLETE. No deltas are fixed.'] + ['- ' + p for p in b['problems']]
    for p in b['flags']: L.append('flag: ' + p)
    L += ['', 'Runs missing from the plan: %d.' % n_missing,
          'Stage B (composites) must not start until this file is committed to the public repo.']
    return '\n'.join(L)


def readout(v):
    f = lambda dev: '%.2fx' % (10 ** abs(dev)) + (' above' if dev > 0 else ' below')
    parts = []
    for r in v['rows']:
        bits = []
        if 'cross_dev' in r:
            bits.append('the memorise/generalise crossover came out at %.2f (log10 params) against %.2f predicted, %s' % (r['cross_meas'], r['cross_law'], f(r['cross_dev'])))
        if 'onset_dev' in r:
            bits.append('grokking started at %.2f against %.2f expected from the paper, %s' % (r['onset_meas'], r['onset_ref'], f(r['onset_dev'])))
        parts.append('p=%d: ' % r['n'] + '; '.join(bits) + '.' if bits else 'p=%d: not measured.' % r['n'])
    head = {'PASS': 'Gate 1 PASSED: our setup reproduces the authors\' recipe within the pre-set factor of 1.5 on all three primes (worst gap %.2f in log10, limit %.2f).',
            'INCONCLUSIVE': 'Gate 1 is INCONCLUSIVE: everything was measured and ordered correctly, but the worst gap (%.2f log10) is bigger than the pre-set limit (%.2f) while still under 0.30. The authors\' own scatter is 0.225, so this may be noise. We do not start the composite grid; we diagnose first.',
            'FAIL': 'Gate 1 FAILED (worst gap %.2f log10, limit %.2f). Before calling it a failed replication we check our own causes. If it stands, the replication note is the deliverable.',
            'INCOMPLETE': 'Gate 1 is INCOMPLETE: some crossing or onset could not be identified (worst measured gap so far %.2f, limit %.2f).'}[v['verdict']]
    tail = {'PASS': 'Next: write predictions.md for the composite grid and commit it publicly before any grid run.',
            'INCONCLUSIVE': 'Next: add denser widths near the measured onset for the offending prime and more seeds, then re-judge with the same rule.',
            'FAIL': 'Next: check units, censoring, GPU numerics; compare Tgen/Tmem curves with the paper shape; no grid.',
            'INCOMPLETE': 'Next: widen or densify the width grid for the affected primes and rerun only those.'}[v['verdict']]
    return head % (v['worst_abs_dev_log10'], v['tol_pass']) + ' ' + ' '.join(parts) + ' ' + tail


def main():
    exit_code = 0
    ap = argparse.ArgumentParser()
    ap.add_argument('--ledger', required=True)
    ap.add_argument('--op', default='/')
    ap.add_argument('--ns', type=int, nargs='*')
    ap.add_argument('--json')
    ap.add_argument('--verdict', choices=['gate1', 'stageA', 'stageB'])
    a = ap.parse_args()
    recs = load(a.ledger)
    ns = a.ns or sorted({r['n'] for r in recs if r['op'] == a.op})
    res = analyse(recs, ns, a.op)
    print('runs in ledger (ok): %d   failed runs are ignored here' % len(recs))
    for n in ns:
        if n in res:
            print(); print(table(n, res[n]['cells']))
            r = res[n]
            fmt = lambda v: 'n/a' if v is None else '%.3f' % v
            print('  cross: measured %s  law %s | onset: measured %s  paper-offset reference %s  [%s]' % (
                fmt(r['cross_meas']), fmt(r['cross_law']), fmt(r['onset_meas']), fmt(r['onset_ref']), r['onset_status']))
    out = dict(results={str(n): {k: v for k, v in r.items() if k != 'cells'} for n, r in res.items()})
    if a.verdict == 'gate1':
        v = gate1_verdict(res); out['gate1'] = v
        print('\nGATE 1: %s   worst |deviation| = %.3f log10 (pass <= %.3f, fail > %.2f)  onset order ok: %s' % (
            v['verdict'], v['worst_abs_dev_log10'], v['tol_pass'], v['tol_fail'], v['onset_order_ok']))
        for p in v['problems']: print('  problem:', p)
        for p in v['flags']: print('  flag:', p)
        print('\nREADOUT:', readout(v))
        have = {r['run_id'] for r in recs}
        import runner
        miss = [runner.run_id(r) for r in runner.plan('gate1') if runner.run_id(r) not in have]
        npl = len(runner.plan('gate1'))
        print('coverage: %d of %d planned runs present, %d missing' % (npl - len(miss), npl, len(miss)))
        out['missing_runs'] = miss
    if a.verdict == 'stageA':
        b = stageA_baseline(res); out['stageA'] = b
        import runner
        have = {r['run_id'] for r in recs}
        plan = runner.plan('stageA') + runner.plan('stageA2')
        miss = [runner.run_id(r) for r in plan if runner.run_id(r) not in have]
        print('\nSTAGE A: %s' % ('COMPLETE' if b['complete'] else 'INCOMPLETE'))
        print('coverage: %d of %d planned runs present, %d missing' % (len(plan) - len(miss), len(plan), len(miss)))
        for p in b['problems']: print('  problem:', p)
        for p in b['flags']: print('  flag:', p)
        md = baseline_md(b, len(miss)); print(); print(md)
        out['missing_runs'] = miss
        exit_code = 3 if miss else 0
        if miss:
            print('\nNOT FINAL: %d planned runs are missing (cells below 10 seeds). Run stageA and stageA2 again until this is 0.' % len(miss))
        Path(a.json).with_name('baseline_draft.md').write_text(md, encoding='utf-8') if a.json else None
    if a.verdict == 'stageB':
        import runner
        have = {r['run_id'] for r in recs}
        plan = runner.plan('stageB')
        miss = [runner.run_id(r) for r in plan if runner.run_id(r) not in have]
        print('\nSTAGE B coverage: %d of %d planned runs present, %d missing' % (len(plan) - len(miss), len(plan), len(miss)))
        bymod = {}
        for r in miss: bymod[r.split('_n')[1].split('_')[0]] = bymod.get(r.split('_n')[1].split('_')[0], 0) + 1
        for k in sorted(bymod, key=int): print('  n=%s: %d missing' % (k, bymod[k]))
        out['missing_runs'] = miss
        if miss:
            print('NOT FINAL: run -Step stageB again until this is 0.')
            exit_code = 3
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=str))
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
