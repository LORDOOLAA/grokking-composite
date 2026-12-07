"""Kaggle port of the stage B driver.

Same plan, same run_ids, same ledger rows as scripts/runner.py on the laptop.
Only the loop around it changes:
  - one worker per visible GPU, so a 2x T4 session uses both cards;
  - a wall-clock deadline, so the session ends itself well before Kaggle's
    12 hour limit and the notebook finishes cleanly;
  - each run's directory is deleted once its ledger row is on disk, so 1,400
    runs cannot fill the 20 GB of /kaggle/working;
  - one worker's exception cannot kill the session: it is written as a failed
    row and the run is retried next session, exactly like a crashed run.

Durability, stated plainly:
  - Every row is appended and fsynced the moment it is produced. If this
    process is killed (crash, OOM, manual stop), every row already written is
    intact and the next run resumes from it.
  - /kaggle/working is NOT permanent. If the whole session is killed (12 hour
    limit, idle timeout, node eviction) and the notebook version never
    finished, that session's new rows are lost. The ledger you uploaded is
    never modified, so nothing from an earlier session can be lost that way.
    That is why this driver stops itself at --max-hours instead of running to
    the limit.

Modes (each is one notebook cell):
  --mode check   print the plan hash and count what is already done. No GPU work.
  --mode setup   download the pinned repo and pip install it. Needs internet on.
  --mode smoke   two tiny composite-multiplication runs in a separate folder.
  --mode run     the real thing.

Nothing here writes to /kaggle/input. Persistent output lives in
/kaggle/working/stageb/ (ledger.jsonl, environment.jsonl, driver.log), and at
the end of a clean run the ledger is also copied to
/kaggle/working/ledger_TO_UPLOAD.jsonl for download.
"""
import argparse, glob, hashlib, json, os, platform, queue, shutil, socket
import subprocess, sys, threading, time, urllib.request, zipfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import law, runner

STAGE = 'stageB'
PLAN_COUNT = 4310
PLAN_SHA256 = '716e4d1b7efb8ab8249365e0dcafec50893a8f2ace6ff1e681695911df0dbfc9'
REPO_COMMIT = '154fbf244687d57a8d1cc8c2db1e2d525af46caf'

WORK = Path(os.environ.get('STAGEB_WORK') or '/kaggle/working')
OUT = WORK / 'stageb'
REPO = Path(os.environ.get('STAGEB_REPO') or (WORK / 'repo'))
INPUT = Path(os.environ.get('STAGEB_INPUT') or '/kaggle/input')
LEDGER = OUT / 'ledger.jsonl'
ENVFILE = OUT / 'environment.jsonl'
DRIVERLOG = OUT / 'driver.log'
THREADS = 1


# ---------------------------------------------------------------- utilities
def log(msg):
    print(msg, flush=True)
    try:
        with open(DRIVERLOG, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    except OSError:
        pass


def append_row(path, rec):
    """Append one JSON line and force it to disk. This is the whole durability story."""
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
        f.flush()
        os.fsync(f.fileno())


def read_ledger(path):
    rows, bad = [], 0
    try:
        text = Path(path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return [], set(), 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            bad += 1
    ok = {r['run_id'] for r in rows if isinstance(r, dict) and r.get('status') == 'ok'}
    return rows, ok, bad


def plan_and_check():
    plan = runner.plan(STAGE)
    ids = [runner.run_id(r) for r in plan]
    h = hashlib.sha256(('\n'.join(ids) + '\n').encode()).hexdigest()   # same bytes as plan_stageB_ids.txt
    log('plan: %d run_ids, sha256 %s' % (len(ids), h))
    if len(ids) != PLAN_COUNT or h != PLAN_SHA256:
        log('PLAN MISMATCH. Expected %d run_ids with sha256 %s.' % (PLAN_COUNT, PLAN_SHA256))
        log('Stopping: run_ids from this machine would not merge with the laptop ledger.')
        raise SystemExit(2)
    log('PLAN OK: identical to the laptop plan, so the run_ids match.')
    return plan, ids


def prepare_out():
    """Pick the fullest ledger available and make it the working ledger. Returns the ok set."""
    OUT.mkdir(parents=True, exist_ok=True)
    cands = []
    if INPUT.exists():
        cands += sorted(INPUT.rglob('ledger*.jsonl'))
    if LEDGER.exists():
        cands.append(LEDGER)
    best, bestn = None, -1
    for p in cands:
        rows, ok, bad = read_ledger(p)
        log('  ledger found: %s  (%d lines, %d ok rows, %d unparseable)' % (p, len(rows), len(ok), bad))
        if len(ok) >= bestn:
            bestn, best = len(ok), (p, ok, bad)
    if best is None:
        log('  no ledger found anywhere: starting from zero')
        return set()
    p, ok, bad = best
    if p.resolve() != LEDGER.resolve():
        shutil.copyfile(p, LEDGER)
        log('  using %s -> copied to %s (%d ok rows)' % (p, LEDGER, len(ok)))
    else:
        log('  using the working ledger in place (%d ok rows)' % len(ok))
    if bad:
        log('  note: %d unparseable line(s) in that ledger. They are ignored and those runs are redone.' % bad)
    return ok


# ------------------------------------------------------------------- setup
def download_repo():
    if (REPO / 'pyproject.toml').exists():
        log('repo already present at %s, reusing it' % REPO)
        return
    url = 'https://github.com/PerceptronV/grokking-capacity/archive/%s.zip' % REPO_COMMIT
    z = WORK / 'repo.zip'
    log('downloading %s' % url)
    urllib.request.urlretrieve(url, z)
    tmp = WORK / '_unzip'
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(z) as f:
        f.extractall(tmp)
    inner = next(tmp.iterdir())
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.move(str(inner), str(REPO))
    shutil.rmtree(tmp, ignore_errors=True)
    z.unlink()
    (REPO / 'COMMIT').write_text(REPO_COMMIT)
    log('repo unpacked at %s with COMMIT %s' % (REPO, REPO_COMMIT))


def pip_install_repo():
    cmd = [sys.executable, '-m', 'pip', 'install', '-e', str(REPO)]
    log('>> ' + ' '.join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        log('pip install failed (exit %d). Internet must be ON for this notebook.' % r.returncode)
        raise SystemExit(3)
    log('pip install ok')


def describe_hardware():
    import torch
    info = dict(python=sys.version, platform=platform.platform(), hostname=socket.gethostname(),
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_available=torch.cuda.is_available(),
                device_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32)
    info['devices'] = [torch.cuda.get_device_name(i) for i in range(info['device_count'])]
    info['gpu'] = info['devices'][0] if info['devices'] else None
    info['gpu_mem_gb'] = (round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
                          if info['devices'] else None)
    for k, v in info.items():
        log('  %-16s %s' % (k, v))
    return info


def device_list(forced=None):
    if forced:
        return [forced]
    import torch
    if not torch.cuda.is_available():
        return ['cpu']
    return ['cuda:%d' % i for i in range(torch.cuda.device_count())]


# ------------------------------------------------------------------ runners
def child_env():
    return dict(os.environ, OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS),
                PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')


def execute_one(r, dev, env):
    """runner.execute, with any exception turned into a failed row instead of a dead session."""
    args = SimpleNamespace(device=dev, repo=str(REPO))
    t0 = time.time()
    try:
        return runner.execute(r, args, OUT, env)
    except BaseException as e:                     # noqa: BLE001 - a bad run must not end the session
        return dict(run_id=runner.run_id(r), kind=r['kind'], n=r['n'], op=r['op'], dim=r['dim'],
                    seed=r['seed'], max_epochs=r['epochs'], rc=-1,
                    wall_s=round(time.time() - t0, 2),
                    params=law.params(r['dim'], r['n']), n_train=law.n_train(r['n'], r['op']),
                    finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), status='failed',
                    error_tail=('driver caught %r' % (e,))[-600:])


def prune(rid, enabled):
    if enabled:
        shutil.rmtree(OUT / 'runs' / rid, ignore_errors=True)


# -------------------------------------------------------------------- modes
def mode_check():
    plan, ids = plan_and_check()
    ok = prepare_out()
    todo = [r for r in plan if runner.run_id(r) not in ok]
    log('already done: %d of %d   still to run: %d' % (len(ids) - len(todo), len(ids), len(todo)))
    bymod = {}
    for r in todo:
        bymod[r['n']] = bymod.get(r['n'], 0) + 1
    log('missing per modulus: ' + ', '.join('n=%d:%d' % (k, bymod[k]) for k in sorted(bymod)))
    log('nothing was run. Next: --mode setup')


def mode_setup():
    download_repo()
    pip_install_repo()
    describe_hardware()
    log('setup done. Next: --mode smoke')


def mode_smoke(forced_device=None):
    env = child_env()
    devs = device_list(forced_device)
    log('smoke devices: %s' % (devs,))
    out = WORK / 'smoke'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    global OUT
    real_out, OUT = OUT, out
    try:
        ok_all = True
        for r in runner.plan('smokemul'):
            rec = execute_one(r, devs[0], env)
            good = rec.get('status') == 'ok' and (rec.get('epochs_run') or 0) >= 1
            ok_all = ok_all and good
            log('  smoke %s -> %s rc=%s epochs=%s wall=%ss %s'
                % (rec['run_id'], rec.get('status'), rec.get('rc'), rec.get('epochs_run'),
                   rec.get('wall_s'), '' if good else 'FAILED'))
            if not good:
                log('  tail: ' + (rec.get('error_tail') or '')[-400:])
    finally:
        OUT = real_out
    if not ok_all:
        log('SMOKE FAILED. Do not run --mode run. Send the output above to me.')
        raise SystemExit(4)
    log('SMOKE PASSED: the repo trains on this GPU and the trace reads back.')


PROBE_FIELDS = ['epochs_run', 'e_train99', 'e_val98', 'e_val99', 'saturated', 'e_sat',
                'final_train', 'final_val']


def mode_probe(run_id=None, forced_device=None):
    """Re-run one run that the laptop already did, and compare every recorded field.

    This answers the one question the two machines raise: whether the same seed is the same
    run under a different torch and CUDA version. It writes nothing to the stage B ledger.
    """
    plan, ids = plan_and_check()
    prepare_out()
    rows, _, _ = read_ledger(LEDGER)
    byid = {r['run_id']: r for r in rows if r.get('status') == 'ok'}
    if run_id:
        target = run_id
    else:
        cands = [r for r in byid.values() if r.get('kind') == 'task' and 0 < (r.get('wall_s') or 1e9) < 120]
        if not cands:
            log('probe: the ledger holds no cheap task row to compare against. Run --mode run first, '
                'or pass --run-id explicitly.')
            raise SystemExit(2)
        target = min(cands, key=lambda r: r['wall_s'])['run_id']
    ref = byid.get(target)
    if ref is None:
        log('probe: %s is not an ok row in the ledger, so there is nothing to compare against.' % target)
        raise SystemExit(2)
    hit = [r for r in plan if runner.run_id(r) == target]
    if not hit:
        log('probe: %s is not in the stage B plan.' % target)
        raise SystemExit(2)
    log('probe: re-running %s (the laptop recorded %.1fs, %s epochs)'
        % (target, ref.get('wall_s') or -1, ref.get('epochs_run')))
    env = child_env()
    devs = device_list(forced_device)
    global OUT
    real_out, OUT = OUT, WORK / 'probe'
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        new = execute_one(hit[0], devs[0], env)
    finally:
        OUT = real_out
    if new.get('status') != 'ok':
        log('probe: the run itself failed here, so nothing can be compared. tail:')
        log('  ' + (new.get('error_tail') or '')[-400:])
        raise SystemExit(5)
    print('', flush=True)
    log('%-14s %14s %14s   %s' % ('field', 'laptop', 'kaggle', 'match'))
    diffs = []
    for f in PROBE_FIELDS:
        a, b = ref.get(f), new.get(f)
        same = (a == b)
        if not same:
            diffs.append(f)
        log('%-14s %14s %14s   %s' % (f, a, b, 'yes' if same else 'NO'))
    log('%-14s %14s %14s   (informational)' % ('wall_s', ref.get('wall_s'), new.get('wall_s')))
    if diffs:
        log('')
        log('PROBE DIFFERS on: %s' % ', '.join(diffs))
        log('Same recipe and same seed, but the two environments do not reproduce the same run to the')
        log('last digit. Every cell is still 10 independent seeds under one recipe, so the analysis')
        log('holds; what cannot be claimed is that a seed is the same draw on both machines.')
        raise SystemExit(5)
    log('')
    log('PROBE MATCH: every recorded field is identical, so a seed reproduces across the two')
    log('environments and the two halves can be described as the same runs on different hardware.')


def mode_run(max_hours, workers, forced_device=None, do_prune=True):
    plan, ids = plan_and_check()
    ok = prepare_out()
    todo = [r for r in plan if runner.run_id(r) not in ok]
    total = len(todo)
    done_already = len(ids) - total

    devs = device_list(forced_device)
    if workers:
        nworkers = max(1, workers)
    elif len(devs) >= 2:
        nworkers = min(2, len(devs))       # one worker per card
    else:
        nworkers = 2                        # one card, two workers: the laptop's proven setting
    log('stage %s: %d runs to do, %d already done' % (STAGE, total, done_already))
    log('devices %s, workers %d, deadline %.1f h from now' % (devs, nworkers, max_hours))
    if total == 0:
        log('nothing left to run: the plan is complete.')
        return

    env = child_env()
    hw = describe_hardware()
    envinfo = dict(hw, stage=STAGE, device=devs[0], workers=nworkers, threads=THREADS,
                   recipe=runner.RECIPE, torch_index=None, repo_commit=REPO_COMMIT,
                   started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                   kaggle_run_type=os.environ.get('KAGGLE_KERNEL_RUN_TYPE'),
                   plan_count=PLAN_COUNT, plan_sha256=PLAN_SHA256,
                   max_hours=max_hours, already_done=done_already, to_do=total,
                   accelerator='kaggle')
    append_row(ENVFILE, envinfo)

    q = queue.Queue()
    for r in todo:
        q.put(r)
    lock = threading.Lock()
    state = dict(n=0, ok=0, failed=0, wall=0.0, max_wall=120.0)
    stop = threading.Event()
    deadline = time.time() + max_hours * 3600.0
    t_start = time.time()

    def worker(dev):
        while not stop.is_set():
            try:
                r = q.get_nowait()
            except queue.Empty:
                return
            with lock:
                budget_left = deadline - time.time()
                guard = state['max_wall'] + 60.0
            if budget_left < guard:
                stop.set()
                q.put(r)                       # not started: keep the count honest
                log('deadline guard hit (%.0fs left, longest run so far %.0fs): stopping cleanly'
                    % (budget_left, state['max_wall']))
                return
            rec = execute_one(r, dev, env)
            with lock:
                append_row(LEDGER, rec)
                state['n'] += 1
                state['wall'] += rec.get('wall_s') or 0.0
                state['max_wall'] = max(state['max_wall'], rec.get('wall_s') or 0.0)
                if rec.get('status') == 'ok':
                    state['ok'] += 1
                else:
                    state['failed'] += 1
                el = time.time() - t_start
                eta = el / state['n'] * (total - state['n'])
                log('[%d/%d] %s %s rc=%s %.0fs  elapsed %.1f min  eta %.1f min'
                    % (state['n'], total, rec['run_id'], rec.get('status'), rec.get('rc'),
                       rec.get('wall_s') or 0.0, el / 60.0, eta / 60.0))
                if rec.get('status') != 'ok':
                    log('      tail: ' + (rec.get('error_tail') or '')[-300:])
            prune(rec['run_id'], do_prune)

    threads = [threading.Thread(target=worker, args=(devs[i % len(devs)],), daemon=False)
               for i in range(nworkers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    left = q.qsize()
    summary = dict(session_runs=state['n'], session_ok=state['ok'], session_failed=state['failed'],
                   session_wall_s=round(state['wall'], 1), not_started=left,
                   elapsed_h=round((time.time() - t_start) / 3600.0, 2),
                   planned=total, already_done=done_already, devices=devs, workers=nworkers,
                   plan_sha256=PLAN_SHA256, finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    (OUT / 'session_summary.json').write_text(json.dumps(summary, indent=1))
    log('')
    log('SESSION DONE: %d runs finished (%d ok, %d failed), %d never started, %.2f h elapsed'
        % (state['n'], state['ok'], state['failed'], left, summary['elapsed_h']))
    rows, oknow, bad = read_ledger(LEDGER)
    log('ledger now holds %d ok rows of %d planned; %d still missing'
        % (len(oknow), PLAN_COUNT, PLAN_COUNT - len(oknow)))
    shutil.copyfile(LEDGER, WORK / 'ledger_TO_UPLOAD.jsonl')
    log('copied the ledger to %s' % (WORK / 'ledger_TO_UPLOAD.jsonl'))
    log('download that file, then send it to me. It contains every row, old and new.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['check', 'setup', 'smoke', 'probe', 'run'])
    ap.add_argument('--max-hours', type=float, default=7.5)
    ap.add_argument('--workers', type=int, default=0, help='0 = one per visible GPU, capped at 2')
    ap.add_argument('--device', default=None, help='force a device (cpu is for local testing only)')
    ap.add_argument('--no-prune', action='store_true', help='keep per-run folders (they eat the 20 GB)')
    ap.add_argument('--run-id', default=None, help='for --mode probe: which run to repeat')
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == 'check':
        mode_check()
    elif a.mode == 'setup':
        mode_setup()
    elif a.mode == 'smoke':
        mode_smoke(a.device)
    elif a.mode == 'probe':
        mode_probe(a.run_id, a.device)
    else:
        mode_run(a.max_hours, a.workers, a.device, not a.no_prune)


if __name__ == '__main__':
    main()
