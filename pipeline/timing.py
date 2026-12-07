"""Print measured wall time per run and project the full gate-1 time. Usage: python timing.py ledger.jsonl [workers]"""
import json, sys, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import runner
recs = {}
for l in Path(sys.argv[1]).read_text().splitlines():
    try:
        r = json.loads(l)
    except Exception:
        continue
    if r.get('status') == 'ok':
        recs[r['run_id']] = r
workers = float(sys.argv[2]) if len(sys.argv) > 2 else 1
print('%d ok runs' % len(recs))
for kind in ('task', 'rand'):
    xs = [r for r in recs.values() if r['kind'] == kind]
    if xs:
        w = [r['wall_s'] for r in xs]; e = [r['epochs_run'] for r in xs]
        s_per_ep = [r['wall_s'] / max(1, r['epochs_run']) for r in xs]
        print('%s: n=%d  wall median %.0fs  max %.0fs  epochs median %d  s/epoch median %.3f' % (
            kind, len(xs), st.median(w), max(w), st.median(e), st.median(s_per_ep)))
print('workers argument: %g (wall times are measured with that many runs in parallel)' % workers)
