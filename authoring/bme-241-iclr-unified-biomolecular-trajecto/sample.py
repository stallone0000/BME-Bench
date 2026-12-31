from pathlib import Path
import json,statistics,sys
for name in sys.argv[1:]:
 p=Path('evidence/r2')/name/'results.json'
 if not p.exists():continue
 j=json.loads(p.read_text())
 print(name,j['elapsed_sec'])
 vals=[]
 for family in j['regimes']:
    rows=[list(c['metrics'].values()) for c in j['cases'] if c['family']==family and 'metrics' in c][:32]
    if rows:
        means=list(map(statistics.mean, zip(*rows)))
        vals.append(means)
        print(family[:4],*[round(x,6) for x in means])
 if vals:print('pool',*[round(statistics.mean(x),6) for x in zip(*vals)])
