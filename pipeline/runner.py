"""Resumable driver. Runs the repo's own groks.py / speed.py as subprocesses,
one run at a time per worker, and appends one JSON line per finished run to a
ledger. Safe to kill and restart: finished runs are skipped, half-finished runs
are redone. No fcntl, no shell, no GPU assumptions beyond --device.

Usage (from the project folder, with the venv python):
  python scripts\\runner.py --stage smoke|pilot|gate1 --repo <path to grokking-capacity> --out results\\gate1
"""
import argparse, glob, json, math, os, platform, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import law

SEEDS_ALL = list(range(42, 52))
SKIP_RAND_ABOVE = 3000   # epochs; random-label runs predicted slower than this are not run (cost, not science)
RECIPE = dict(depth=2, heads=1, dropout=0.2, lr=0.001, weight_decay=1.0, beta1=0.9,
              beta2=0.98, batch_size=512, train_fraction=0.5, epochs=5000)


def widths_for(n, op, k=12):
    c = law.log10_cross_law(n, op)
    d_on = law.width_for_params(10 ** (c + law.PAPER_MEDIAN_LOG_RESIDUAL), n)
    d_cr = law.width_for_params(10 ** c, n)
    lo, hi = 0.80 * d_on, 1.25 * d_cr
    ws = {int(2 * round((lo * (hi / lo) ** (i / (k - 1))) / 2)) for i in range(k)}
    return sorted(ws)


# Stage B: composite moduli, multiplication. Widths: bottom as in widths_for (0.80 x the width at L-0.17),
# TOP at the width for L+0.40 (declared change after Stage A: the multiplication crossover sits near L+0.18),
# 14 geometric widths so onset spacing stays near 0.06 log10. Only the width column changes; rules and L(n) do not.
B_CHUNKS = {1: (105, 98, 106, 100), 2: (110, 108, 119), 3: (114, 117, 134), 4: (130, 125, 143), 5: (138, 135, 121)}


def widths_for_B(n, op='*', k=14):
    c = law.log10_cross_law(n, op)
    lo = 0.80 * law.width_for_params(10 ** (c + law.PAPER_MEDIAN_LOG_RESIDUAL), n)
    hi = law.width_for_params(10 ** (c + 0.40), n)
    return sorted({int(2 * round((lo * (hi / lo) ** (i / (k - 1))) / 2)) for i in range(k)})


def plan(stage):
    """Return list of run dicts in execution order (interleaved so partial results are usable)."""
    runs = []
    if stage == 'smoke':
        for kind in ('task', 'rand'):
            runs.append(dict(kind=kind, n=13, op='/', dim=16, seed=42, epochs=40))
        return runs
    if stage == 'pilot':
        for dim in (56, 64, 72):
            for seed in (42, 43):
                for kind in ('task', 'rand'):
                    runs.append(dict(kind=kind, n=97, op='/', dim=dim, seed=seed, epochs=RECIPE['epochs']))
        return runs
    if stage == 'gate1':
        for n in (97, 113, 139):
            for dim in widths_for(n, '/'):
                for seed in SEEDS_ALL:
                    for kind in ('task', 'rand'):
                        if kind == 'rand' and law.tmem_law(dim, n, '/') > SKIP_RAND_ABOVE:
                            continue    # would hit the 5000-epoch cap: censored, excluded from the mean anyway
                        runs.append(dict(kind=kind, n=n, op='/', dim=dim, seed=seed, epochs=RECIPE['epochs']))
        return runs
    if stage == 'smokemul':
        # composite n is accepted under op '*': 15 = 3*5, 40 epochs, just proves the code path on this machine
        for kind in ('task', 'rand'):
            runs.append(dict(kind=kind, n=15, op='*', dim=16, seed=42, epochs=40))
        return runs
    if stage == 'stageA':
        # Pre-registered Stage A: multiplication mod PRIME n. Same recipe and rand-skip rule as gate 1.
        for n in (97, 113, 127, 139):
            for dim in widths_for(n, '*'):
                for seed in SEEDS_ALL:
                    for kind in ('task', 'rand'):
                        if kind == 'rand' and law.tmem_law(dim, n, '*') > SKIP_RAND_ABOVE:
                            continue
                        runs.append(dict(kind=kind, n=n, op='*', dim=dim, seed=seed, epochs=RECIPE['epochs']))
        return runs
    if stage == 'stageA2':
        # Declared deviation, made after seeing Stage A: the multiplication crossover lies about +0.18 log10 above
        # the law, i.e. at or beyond the top width of the pre-set grid. These extra TOP widths bracket it.
        # Same recipe, 10 seeds, task + rand. Written into the same ledger as stageA.
        extra = {97: (90, 98, 106), 113: (114, 122, 136), 127: (140, 152, 168), 139: (166, 180, 200)}
        for n, dims in extra.items():
            for dim in dims:
                for seed in SEEDS_ALL:
                    for kind in ('task', 'rand'):
                        runs.append(dict(kind=kind, n=n, op='*', dim=dim, seed=seed, epochs=RECIPE['epochs']))
        return runs
    if stage.startswith('stageB'):
        chunks = sorted(B_CHUNKS) if stage == 'stageB' else [int(stage[-1])]
        for n in [m for c in chunks for m in B_CHUNKS[c]]:
            for dim in widths_for_B(n):
                for seed in SEEDS_ALL:
                    for kind in ('task', 'rand'):
                        if kind == 'rand' and law.tmem_law(dim, n, '*') > SKIP_RAND_ABOVE:
                            continue
                        runs.append(dict(kind=kind, n=n, op='*', dim=dim, seed=seed, epochs=RECIPE['epochs']))
        return runs
    raise SystemExit('unknown stage ' + stage)


def run_id(r):
    return '%s_op%s_n%d_d%d_s%d' % (r['kind'], {'/': 'div', '*': 'mul'}[r['op']], r['n'], r['dim'], r['seed'])


def first_epoch(arr, thr):
    for i, v in enumerate(arr):
        if v >= thr:
            return i + 1
    return None


def build_cmd(r, device, db, repo_python):
    base = [repo_python, '-m']
    common = ['--p', str(r['n']), '--seed', str(r['seed']), '--dim', str(r['dim']),
              '--depth', str(RECIPE['depth']), '--heads', str(RECIPE['heads']),
              '--dropout', str(RECIPE['dropout']), '--init-scale', '1.0',
              '--lr', str(RECIPE['lr']), '--weight-decay', str(RECIPE['weight_decay']),
              '--beta1', str(RECIPE['beta1']), '--beta2', str(RECIPE['beta2']),
              '--batch-size', str(RECIPE['batch_size']), '--epochs', str(r['epochs']),
              '--mup-base', '0', '--device', device, '--db-path', db,
              '--operation', r['op'], '--train-fraction', str(RECIPE['train_fraction']),
              '--split-type', 'random']
    if r['kind'] == 'task':
        return base + ['grokking_capacity.experiments.groks'] + common + [
            '--early-stopping-train', '0.99', '--early-stopping-val', '0.99', '--patience', '-1',
            '--min-delta', '0.0001', '--ignore-memorisation', '--norm-log-every', '0',
            '--post-grok-epochs', '0']
    ns = law.n_train(r['n'], r['op'])
    return base + ['grokking_capacity.experiments.speed'] + common + [
        '--n-samples', str(ns), '--saturation-threshold', '99.0', '--patience', '0']


def execute(r, args, out, env):
    rid = run_id(r)
    rdir = out / 'runs' / rid
    if rdir.exists():
        shutil.rmtree(rdir)
    rdir.mkdir(parents=True)
    e = dict(env)
    e['GC_DATA_DIR'] = str(rdir / 'data')
    cmd = build_cmd(r, args.device, str(rdir / 'runs.db'), sys.executable)
    t0 = time.time()
    with open(rdir / 'stdout.log', 'wb') as lf:
        proc = subprocess.run(cmd, cwd=args.repo, env=e, stdout=lf, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    rec = dict(run_id=rid, kind=r['kind'], n=r['n'], op=r['op'], dim=r['dim'], seed=r['seed'],
               max_epochs=r['epochs'], rc=proc.returncode, wall_s=round(wall, 2),
               params=law.params(r['dim'], r['n']), n_train=law.n_train(r['n'], r['op']),
               finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    traces = glob.glob(str(rdir / 'data' / '**' / 'trace.npz'), recursive=True)
    if proc.returncode != 0 or not traces:
        rec['status'] = 'failed'
        tail = (rdir / 'stdout.log').read_bytes()[-600:].decode('utf-8', 'replace')
        rec['error_tail'] = tail
        return rec
    import numpy as np
    z = np.load(traces[0], allow_pickle=True)
    if r['kind'] == 'task':
        tr, va = z['train_acc'], z['val_acc']            # stored in PERCENT by groks.py
        rec.update(status='ok', epochs_run=int(len(tr)), e_train99=first_epoch(tr, 99.0),
                   e_val98=first_epoch(va, 98.0), e_val99=first_epoch(va, 99.0),
                   final_train=float(tr[-1]) / 100.0, final_val=float(va[-1]) / 100.0)
    else:
        acc = z['train_acc_trace']                       # percent
        sat = bool(z['saturated'])
        rec.update(status='ok', epochs_run=int(len(acc)), saturated=sat,
                   e_sat=first_epoch(acc, 99.0) if sat else None, final_train=float(acc[-1]) / 100.0)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['smoke', 'pilot', 'gate1', 'smokemul', 'stageA', 'stageA2', 'stageB1', 'stageB2', 'stageB3', 'stageB4', 'stageB5', 'stageB'])
    ap.add_argument('--repo', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--threads', type=int, default=1, help='OMP/MKL threads per worker process')
    ap.add_argument('--limit', type=int, default=0, help='stop after this many new runs (testing)')
    args = ap.parse_args()
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    class Tee:
        def __init__(self, *fs): self.fs = fs
        def write(self, x):
            for f in self.fs: f.write(x); f.flush()
        def flush(self):
            for f in self.fs: f.flush()
    sys.stdout = Tee(sys.__stdout__, open(out / 'driver.log', 'a', encoding='utf-8'))
    args.repo = str(Path(args.repo).resolve())

    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    import torch
    envinfo = dict(stage=args.stage, device=args.device, workers=args.workers, threads=args.threads,
                   python=sys.version, platform=platform.platform(), torch=torch.__version__,
                   cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                   gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
                   gpu_mem_gb=(round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
                               if torch.cuda.is_available() else None),
                   tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                   tf32_cudnn=torch.backends.cudnn.allow_tf32, recipe=RECIPE,
                   started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    ti = out / 'torch_index.txt'
    envinfo['torch_index'] = ti.read_text().strip() if ti.exists() else None
    cf = Path(args.repo) / 'COMMIT'
    if cf.exists():
        envinfo['repo_commit'] = cf.read_text().strip()
    else:
      try:
        envinfo['repo_commit'] = subprocess.run(['git', '-C', args.repo, 'rev-parse', 'HEAD'],
                                                capture_output=True, text=True).stdout.strip() or None
      except Exception:
        envinfo['repo_commit'] = None
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('ERROR: --device %s requested but torch.cuda.is_available() is False. '
                         'This is probably the CPU-only torch wheel. Stop and send this message back.' % args.device)
    with open(out / 'environment.jsonl', 'a') as f:
        f.write(json.dumps(envinfo) + '\n')
    print(json.dumps(envinfo, indent=1))

    ledger = out / 'ledger.jsonl'
    done = set()
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            try:
                rec = json.loads(line)
                if rec.get('status') == 'ok':
                    done.add(rec['run_id'])
            except Exception:
                pass                                   # torn last line from an interrupted write
    todo = [r for r in plan(args.stage) if run_id(r) not in done]
    if args.limit:
        todo = todo[:args.limit]
    total = len(todo)
    print('stage %s: %d runs to do, %d already done' % (args.stage, total, len(done)), flush=True)
    lock = threading.Lock()
    state = dict(n=0, wall=0.0)
    t_start = time.time()

    def work(r):
        rec = execute(r, args, out, env)
        with lock:
            with open(ledger, 'a') as f:
                f.write(json.dumps(rec) + '\n'); f.flush(); os.fsync(f.fileno())
            state['n'] += 1
            el = time.time() - t_start
            eta = el / state['n'] * (total - state['n'])
            print('[%d/%d] %s %s rc=%s %.0fs  elapsed %.1f min  eta %.1f min' % (
                state['n'], total, rec['run_id'], rec['status'], rec['rc'], rec['wall_s'],
                el / 60, eta / 60), flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        list(ex.map(work, todo))
    print('DONE. Ledger:', ledger)


if __name__ == '__main__':
    main()
