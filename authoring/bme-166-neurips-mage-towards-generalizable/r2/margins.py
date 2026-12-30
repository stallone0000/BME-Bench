from pathlib import Path
import json
for f in sorted(Path(__file__).parent.glob('oracle-*/results.json')):
    if 'pilot' in str(f): continue
    d=json.loads(f.read_text())
    rows={x['id']:x for x in d['cases']}
    print(f.parent.name,d['counts'],d['summary']['total_elapsed_sec'])
    for prefix in ['36,40,32','40,40,44','32,36,40','40,32,36','pooled','worst_period']:
        print(prefix,*[c.get('headroom_pct') for k,c in rows.items() if k.startswith(prefix+'_')])
