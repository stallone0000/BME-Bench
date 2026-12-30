"""Summarize round-2 B control results. Usage: summarize2.py name..."""
import json, sys
from pathlib import Path
here = Path(__file__).resolve().parent / 'r2'
axes = ['motion', 'supervision', 'overlap', 'flicker', 'tail']
for name in sys.argv[1:]:
    r = json.loads((here / name / 'logs' / 'results.json').read_text())
    c = r['counts']
    fams = r['families']
    multi = [k for k, v in fams.items() if k != 'pooled' and len(v.get('failed') or []) >= 2]
    failed_fams = [k for k, v in fams.items() if not v['ok']]
    cases_bad = [row['id'] for row in r['cases'] if not row['ok']]
    print(f"## {name}: pass {c['pass']}/{c['total']} fail {c['fail']} error={r.get('error')} peak={r.get('peak_bytes')}")
    print(f"failed families: {failed_fams}")
    print(f"regimes failing >=2 axes: {multi}")
    print(f"failed per-case safety: {cases_bad}")
    if '--table' in sys.argv[0:] or True:
        for k, v in fams.items():
            if 'metrics' in v:
                print('|', k, '|', ' | '.join('%.6g' % m for m in v['metrics']), '|', ','.join(v['failed']) or '-', '|')
    if r['cases'] and 'det_min' in r['cases'][0]:
        ok = [row for row in r['cases'] if 'det_min' in row]
        print('extrema det_min %.6g det_max %.6g area %.6g worst %.6g' % (
            min(x['det_min'] for x in ok), max(x['det_max'] for x in ok),
            max(x['area'] for x in ok), max(x['worst'] for x in ok)))
    print()
