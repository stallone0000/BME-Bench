import json, glob
from pathlib import Path
for file in sorted(Path(__file__).parent.glob('*/results.json')):
 r=json.loads(file.read_text())
 print(file.parent.name,r['counts'],r['resources'],r['reward'])
 if 'regimes' in r["metrics"]:
  m = r["metrics"]
  print('discovery',sum(z['disc_sec'] for z in m['experiments'].values()),'readout',sum(sum(z['lane_sec']) for z in m['experiments'].values()))
  for n,g in {**m['regimes'],'Pooled':m['pooled']}.items():
   print(n,' '.join(f'{x:.5f}' for x in g.values()),[c['detail'].split()[-1] for c in r['cases'] if c['family']==n and c['id'].endswith('_cap')])
