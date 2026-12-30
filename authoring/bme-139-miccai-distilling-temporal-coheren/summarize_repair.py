import sys,json
from pathlib import Path
for name in sys.argv[1:]:
 d=json.loads((Path('repair-logs')/name/'results.json').read_text())
 print(name,d['counts'])
 if not d.get('axes') or 'metrics' not in d['families']['pooled']:continue
 for key in ['pooled','weak_capsule']:
    print(key,*[round(x,6) for x in d['families'][key]['metrics']])
 for i,k in enumerate(d['axes']):
    print(k,max((round(v['metrics'][i],6),a) for a,v in d['families'].items()))
 print([k for k,v in d['families'].items() if len(v['failed'])>=2])
