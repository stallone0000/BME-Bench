from pathlib import Path
import sys,json
for run in sys.argv[1:]:
    p=Path(__file__).resolve().parents[1]/'r1-runs'/run/'results.json'
    if not p.exists(): continue
    d=json.loads(p.read_text())
    print(run, d['counts'],d.get('summary',{}).get('elapsed_sec'))
    def row(name,values):print(name,*['%.5f'%x for x in values.values()])
    for c in d['cases']:
        if c['id'].startswith('R') and 'metrics' in c:row(c['id'][:3],c['metrics'])
        elif not c['passed'] and 'metrics' not in c: print(c['detail'][:90])
    for k in ['pooled','max_regime','pooled_headroom_pct','max_regime_headroom_pct']:
        if k in d.get('summary',{}):row(k,d['summary'][k])
