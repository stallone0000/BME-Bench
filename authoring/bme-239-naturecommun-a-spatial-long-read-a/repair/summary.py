from pathlib import Path
import json,sys
for path in sys.argv[1:]:
 p=Path(path)/'results.json'
 if not p.exists():continue
 d=json.loads(p.read_text())
 print(path,d['counts'],d['elapsed_sec'],d.get('fatal_error',''))
 if not d['metrics']: continue
 for row in d['metrics']:
    if row.startswith('combined'):
        print(row,' '.join(f"{v['value']:.5f} {v['headroom_pct']:.2f}%" for v in d['metrics'][row].values()))
 print('binding', {k:min((v[k]['headroom_pct'],r) for r,v in d['metrics'].items()) for k in d['metrics']['pooled']})
