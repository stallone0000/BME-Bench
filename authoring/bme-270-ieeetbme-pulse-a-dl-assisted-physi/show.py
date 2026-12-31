import json,sys
from pathlib import Path
for name in sys.argv[1:]:
    r=json.loads((Path(__file__).parent/'repair'/name/'results.json').read_text())
    print(name,r['counts'],r['elapsed_sec'])
    for k,v in r['families'].items():
        if k.startswith('R'):print(k[:3], ' '.join(f'{x:.5f}' for x in v['mean_metrics'].values()))
    for row in ('pooled','worst'):
        print(row,*[round(v[row],6) for v in r['sla'].values()])
    for c in r['cases'][:9]:
        if not c['passed']:print(c)
