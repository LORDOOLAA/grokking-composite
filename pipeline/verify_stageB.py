"""Integrity check for a results folder before the numbers are used.

Reads ledger.jsonl, driver.log and environment.jsonl from one results folder and
answers: is every planned run present exactly once, did any run leave a partial
or garbled row, and where did a hard kill (power loss) land.

Read-only. Standard library only. Nothing is modified.

Usage (from the project folder):
  python scripts\\verify_stageB.py --dir results\\stageB
  python scripts\\verify_stageB.py --dir results\\stageB --stage stageA

Exit code 0 = clean, 1 = problems found, 2 = could not check something.
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import runner, law

BANNER = re.compile(r'^stage (\S+): (\d+) runs to do, (\d+) already done')
PROG = re.compile(r'^\[(\d+)/(\d+)\] (\S+) (\S+) rc=(\S+) (\S+)s')
TS = '%Y-%m-%dT%H:%M:%S%z'


def plan_for(stage):
    if stage == 'stageA':
        return runner.plan('stageA') + runner.plan('stageA2')
    return runner.plan(stage)


def parse_ts(s):
    import datetime
    try:
        return datetime.datetime.strptime(s, TS)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True, help='results folder, e.g. results\\stageB')
    ap.add_argument('--stage', default='stageB')
    ap.add_argument('--window', type=int, default=0,
                    help='also print plan positions window-5 .. window+5')
    a = ap.parse_args()
    d = Path(a.dir)
    problems, notes = [], []

    # ---------- A. ledger lines ----------
    lp = d / 'ledger.jsonl'
    if not lp.exists():
        print('NO LEDGER at %s' % lp)
        return 2
    raw = lp.read_text(encoding='utf-8', errors='replace').splitlines()
    rows, torn = [], []
    for i, line in enumerate(raw, 1):
        if not line.strip():
            torn.append((i, 'blank line'))
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            torn.append((i, line[:120]))
    print('LEDGER %s' % lp)
    print('  lines: %d   parsed: %d   unparseable: %d' % (len(raw), len(rows), len(torn)))
    for i, frag in torn:
        print('  unparseable line %d: %s' % (i, frag))
    if len(torn) > 1:
        problems.append('%d unparseable ledger lines (at most one torn line is expected)' % len(torn))
    elif torn:
        notes.append('1 unparseable line (expected at most once, from a kill during a ledger write); '
                     'that run is redone, not skipped')

    # ---------- B. statuses ----------
    ok = [r for r in rows if r.get('status') == 'ok']
    bad = [r for r in rows if r.get('status') != 'ok']
    print('  rows ok: %d   not ok: %d' % (len(ok), len(bad)))
    for r in bad:
        print('  NOT OK %s status=%s rc=%s wall=%ss' % (r.get('run_id'), r.get('status'),
                                                        r.get('rc'), r.get('wall_s')))
        tail = (r.get('error_tail') or '').strip().replace('\n', ' | ')[-180:]
        if tail:
            print('      tail: %s' % tail)
    if bad:
        notes.append('%d non-ok row(s); the runner retries those on every restart, so a run can appear '
                     'more than once (failed then ok). That is expected, not corruption.' % len(bad))

    # ---------- C. duplicates ----------
    seen_ok, dup_ok, ok_and_bad = {}, [], []
    for r in rows:
        rid = r.get('run_id')
        if r.get('status') == 'ok':
            if rid in seen_ok:
                dup_ok.append(rid)
            seen_ok[rid] = r
        elif rid in seen_ok or any(x.get('run_id') == rid for x in bad):
            ok_and_bad.append(rid)
    if dup_ok:
        problems.append('%d run_id(s) have TWO ok rows: %s' % (len(dup_ok), ', '.join(sorted(set(dup_ok))[:8])))
    if ok_and_bad:
        notes.append('%d run_id(s) appear as both failed and ok (expected after a retry): %s'
                     % (len(set(ok_and_bad)), ', '.join(sorted(set(ok_and_bad))[:8])))

    # ---------- D. field sanity ----------
    print('FIELD CHECKS on ok rows')
    nsus = 0
    for r in ok:
        bad_bits = []
        for k in ('run_id', 'kind', 'n', 'op', 'dim', 'seed', 'max_epochs', 'rc', 'wall_s', 'finished_at'):
            if k not in r:
                bad_bits.append('missing %s' % k)
        if r.get('rc') != 0:
            bad_bits.append('rc=%s with status ok' % r.get('rc'))
        er, me = r.get('epochs_run'), r.get('max_epochs')
        if not isinstance(er, int) or er < 1:
            bad_bits.append('epochs_run=%r' % (er,))
        elif isinstance(me, int) and er > me:
            bad_bits.append('epochs_run %d > max_epochs %d' % (er, me))
        w = r.get('wall_s')
        if not isinstance(w, (int, float)) or w < 1.0:
            bad_bits.append('wall_s=%r' % (w,))
        try:
            if abs(r.get('params') - law.params(r['dim'], r['n'])) > 1e-6:
                bad_bits.append('params %r != law.params(%d,%d)' % (r.get('params'), r['dim'], r['n']))
        except Exception:
            bad_bits.append('params not checkable')
        try:
            if r.get('n_train') != law.n_train(r['n'], r['op']):
                bad_bits.append('n_train %r != %r' % (r.get('n_train'), law.n_train(r['n'], r['op'])))
        except Exception:
            pass
        if r.get('kind') == 'task':
            if 'e_train99' not in r or 'e_val98' not in r or 'e_val99' not in r:
                bad_bits.append('task row missing epoch keys')
        elif r.get('kind') == 'rand':
            if 'saturated' not in r or 'e_sat' not in r:
                bad_bits.append('rand row missing saturation keys')
        if parse_ts(r.get('finished_at') or '') is None:
            bad_bits.append('finished_at=%r' % (r.get('finished_at'),))
        if bad_bits:
            nsus += 1
            if nsus <= 15:
                print('  SUSPECT %s: %s' % (r.get('run_id'), '; '.join(bad_bits)))
    if nsus:
        problems.append('%d ok row(s) failed a field check (see SUSPECT lines)' % nsus)
    else:
        print('  all %d ok rows pass: rc=0, 1<=epochs_run<=max_epochs, wall_s>=1, params/n_train match law, timestamps parse' % len(ok))
    if ok:
        ws = sorted(r['wall_s'] for r in ok if isinstance(r.get('wall_s'), (int, float)))
        es = sorted(r['epochs_run'] for r in ok if isinstance(r.get('epochs_run'), int))
        print('  wall_s min/median/max: %.1f / %.1f / %.1f' % (ws[0], ws[len(ws) // 2], ws[-1]))
        print('  epochs_run min/median/max: %d / %d / %d' % (es[0], es[len(es) // 2], es[-1]))

    # ---------- E. coverage ----------
    plan = plan_for(a.stage)
    pids = [runner.run_id(r) for r in plan]
    have = set(seen_ok)
    missing = [x for x in pids if x not in have]
    extra = sorted(have - set(pids))
    print('COVERAGE (stage %s)' % a.stage)
    print('  plan: %d runs   present: %d   missing: %d   not in plan: %d'
          % (len(pids), len(pids) - len(missing), len(missing), len(extra)))
    bymod = {}
    for rid in missing:
        m = re.search(r'_n(\d+)_', rid)
        if m:
            bymod[m.group(1)] = bymod.get(m.group(1), 0) + 1
    for k in sorted(bymod, key=int):
        print('  missing n=%s: %d' % (k, bymod[k]))
    for rid in extra[:15]:
        print('  NOT IN PLAN: %s' % rid)
    if extra:
        problems.append('%d ok rows are not in the plan for this stage (wrong --stage, or a changed law.py)' % len(extra))
    if a.window:
        print('  plan positions %d-%d:' % (a.window - 5, a.window + 5))
        for i in range(max(1, a.window - 5), min(len(pids), a.window + 5) + 1):
            rid = pids[i - 1]
            print('    %5d  %s  %s' % (i, rid, 'ok' if rid in have else 'MISSING'))

    # ---------- F. seeds per cell ----------
    exp, act = {}, {}
    for r in plan:
        if r.get('op') != '*':
            continue
        exp.setdefault((r['n'], r['dim'], r['kind']), set()).add(r['seed'])
    for r in ok:
        if r.get('op') != '*':
            continue
        act.setdefault((r['n'], r['dim'], r['kind']), set()).add(r['seed'])
    notstarted = [k for k, v in exp.items() if not act.get(k)]
    short = [(k, act[k], v) for k, v in exp.items() if act.get(k) and act[k] != v]
    print('SEEDS PER CELL: %d cells in the plan, %d not started, %d part filled, %d complete'
          % (len(exp), len(notstarted), len(short), len(exp) - len(notstarted) - len(short)))
    for (n, dim, kind), have, want in sorted(short)[:20]:
        print('  INCOMPLETE n=%d d=%d %s: %d of %d seeds, missing %s'
              % (n, dim, kind, len(have), len(want), sorted(want - have)[:12]))
    if len(short) > 20:
        print('  ... and %d more incomplete cells' % (len(short) - 20))
    if short:
        problems.append('%d cell(s) do not have every seed the plan calls for' % len(short))
    elif notstarted:
        print('  every cell that has started has all its seeds; %d cell(s) not started yet'
              % len(notstarted))
    else:
        print('  every cell in the plan has exactly the seeds the plan calls for')

    # ---------- F2. slow rows, epoch caps, early exits ----------
    bycell = {}
    for r in ok:
        bycell.setdefault((r['n'], r['dim'], r['kind']), []).append(r)
    slow, slower, caps, early = [], [], [], []
    for k, v in sorted(bycell.items()):
        spe = {}
        for r in v:
            e = r.get('epochs_run')
            spe[id(r)] = (r['wall_s'] / e) if isinstance(e, int) and e > 0 and r.get('wall_s') else None
        vals = sorted(x for x in spe.values() if x)
        if not vals:
            continue
        med_spe = vals[len(vals) // 2]
        med_wall = sorted(x['wall_s'] for x in v)[len(v) // 2]
        med_ep = sorted(x['epochs_run'] for x in v)[len(v) // 2]
        for r in v:
            s_ = spe[id(r)]
            if s_ and med_spe:
                ratio = s_ / med_spe
                if ratio > 5:
                    slow.append((ratio, k, r, s_, med_spe, med_wall, med_ep))
                elif ratio > 2:
                    slower.append((ratio, k, r, s_, med_spe, med_wall, med_ep))
            if r.get('epochs_run') == r.get('max_epochs'):
                caps.append((k, r))
            ev9 = r.get('e_val99')
            if isinstance(ev9, int) and isinstance(r.get('epochs_run'), int) and r['epochs_run'] < ev9:
                early.append((k, r))
    slow.sort(reverse=True)
    slower.sort(reverse=True)
    print('SLOW ROWS (seconds per epoch above 5x the cell median)')
    if not slow:
        print('  none')
    for ratio, k, r, s_, med_spe, med_wall, med_ep in slow[:20]:
        print('  %.1fx  %s' % (ratio, r['run_id']))
        print('      %.3f s/epoch against a cell median of %.3f; wall %.0fs against %.0fs; '
              'epochs %d against %d' % (s_, med_spe, r['wall_s'], med_wall, r['epochs_run'], med_ep))
        problems.append('%s ran at %.1fx the cell median cost per epoch (slow machine, not a bad row)'
                        % (r['run_id'], ratio))
    print('  also above 2x but below 5x: %d' % len(slower))
    for ratio, k, r, s_, med_spe, med_wall, med_ep in slower[:10]:
        print('  %.1fx  %-28s wall %.0fs vs %.0fs, epochs %d vs %d'
              % (ratio, r['run_id'], r['wall_s'], med_wall, r['epochs_run'], med_ep))
    print('EPOCH CAPS (epochs_run equal to max_epochs)')
    if not caps:
        print('  none')
    capcells = {}
    for k, r in caps:
        capcells.setdefault(k, []).append(r)
    for k, v in sorted(capcells.items()):
        sat = sum(1 for r in v if r.get('saturated'))
        print('  n=%d d=%d %s: %d of %d rows at the cap (saturated %d)'
              % (k[0], k[1], k[2], len(v), len(bycell[k]), sat))
        for r in v[:12]:
            print('      %s saturated=%s e_sat=%s e_train99=%s e_val99=%s'
                  % (r['run_id'], r.get('saturated'), r.get('e_sat'),
                     r.get('e_train99'), r.get('e_val99')))
    print('TASK ROWS THAT STOPPED BEFORE THEIR OWN 99%% VAL EPOCH: %d' % len(early))
    for k, r in early[:10]:
        print('  %s epochs_run=%d but e_val99=%d' % (r['run_id'], r['epochs_run'], r['e_val99']))
    if early:
        problems.append('%d task row(s) stopped before the epoch their own val99 field names' % len(early))

    # ---------- G. driver.log sessions ----------
    dl = d / 'driver.log'
    print('DRIVER LOG %s' % dl)
    if not dl.exists():
        print('  not found, skipping the restart/session check')
        notes.append('driver.log missing: the kill boundary could not be located from the log')
    else:
        envs = []
        ep = d / 'environment.jsonl'
        if ep.exists():
            for line in ep.read_text(encoding='utf-8', errors='replace').splitlines():
                try:
                    envs.append(json.loads(line))
                except Exception:
                    pass
        sessions, cur = [], None
        for line in dl.read_text(encoding='utf-8', errors='replace').splitlines():
            mb = BANNER.match(line.strip())
            if mb:
                cur = dict(stage=mb.group(1), todo=int(mb.group(2)), done=int(mb.group(3)),
                           lines=[], last_idx=0, ok=0, nonok=0)
                sessions.append(cur)
                continue
            mp = PROG.match(line.strip())
            if mp and cur is not None:
                cur['lines'].append((int(mp.group(1)), mp.group(3), mp.group(4)))
                cur['last_idx'] = int(mp.group(1))
                if mp.group(4) == 'ok':
                    cur['ok'] += 1
                else:
                    cur['nonok'] += 1
        for i, s in enumerate(sessions, 1):
            st = envs[i - 1].get('started_at') if i - 1 < len(envs) else None
            print('  session %d: %d to do, %d already done, printed %d (ok %d, non-ok %d)%s'
                  % (i, s['todo'], s['done'], len(s['lines']), s['ok'], s['nonok'],
                     (', started %s' % st) if st else ''))
            if s['lines']:
                print('      last printed: [%d] %s' % (s['last_idx'], s['lines'][-1][1]))
        for i in range(1, len(sessions)):
            prev, nxt = sessions[i - 1], sessions[i]
            if prev['todo'] + prev['done'] != nxt['todo'] + nxt['done']:
                problems.append('session %d and %d disagree on the plan size (%d vs %d): law.py or the '
                                'stage plan changed between sessions'
                                % (i, i + 1, prev['todo'] + prev['done'], nxt['todo'] + nxt['done']))
            if nxt['done'] != prev['done'] + prev['ok']:
                problems.append('restart checksum: session %d says %d already done, but sessions 1..%d '
                                'completed %d (difference %+d)'
                                % (i + 1, nxt['done'], i, prev['done'] + prev['ok'],
                                   nxt['done'] - (prev['done'] + prev['ok'])))
            if prev['lines']:
                base = nxt['done']
                guess = prev['done'] + prev['last_idx']
                if guess != base:
                    notes.append('session %d boundary: the restart says %d done but the last printed index '
                                 'implies %d (a driver.log line lost to the kill, or a row lost/duplicated)'
                                 % (i + 1, base, guess))
                nxt_ids = [pids[base + k] for k in (0, 1) if base + k < len(pids)]
                print('  kill boundary after session %d: %d runs were in flight'
                      % (i, len(nxt_ids)))
                nxt_start = envs[i]['started_at'] if i < len(envs) else None
                for rid in nxt_ids:
                    if rid not in seen_ok:
                        print('      in flight: %s -> NO ok row (redone or still missing)' % rid)
                        continue
                    ft = parse_ts(seen_ok[rid].get('finished_at') or '')
                    st = parse_ts(nxt_start or '')
                    if ft and st:
                        print('      in flight: %s -> ok row finished %s, restart at %s (%s)'
                              % (rid, seen_ok[rid]['finished_at'], nxt_start,
                                 'AFTER the restart, so it was redone cleanly' if ft >= st
                                 else 'BEFORE the restart: impossible, investigate'))
                        if ft < st:
                            problems.append('%s has an ok row from before the restart it could not have run in' % rid)
                    else:
                        print('      in flight: %s -> ok row present (no timestamps to compare)' % rid)
        if sessions and sessions[0]['done'] != 0:
            notes.append('the first logged session already had %d runs done (log started mid-stage or '
                         'the log was rotated)' % sessions[0]['done'])

    # ---------- H. verdict ----------
    print('')
    print('VERDICT: %s' % ('PROBLEMS FOUND' if problems else 'clean'))
    for p in problems:
        print('  PROBLEM: %s' % p)
    for n in notes:
        print('  note: %s' % n)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
