"""Validate native receipts against the published acceptance rules."""
import json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent
contract=(root.parents[2]/'tasks'/root.parent.name/'environment/CONTRACT.md').read_text()
limits=[[float(i) for i in line.split('|')[2:-1]] for line in contract.splitlines() if line.startswith(('| Pooled mean |','| Maximum within each regime |'))]
assert len(limits)==2
for name in sys.argv[1:]:
 d=root/name
 z=json.loads((d/'results.json').read_text())
 dataset='holdout' if name.startswith('holdout') else 'dev'
 if name.startswith('blind'):dataset='blind'
 if name.startswith('pilot'):dataset='pilot'
 if name.startswith('fresh'):dataset='fresh'
 scales=json.loads((root/(dataset+'.scale')).read_text())
 rows=z['cases'][:16]
 assert len(rows)==16 and len(z['families'])==30
 for i,r in enumerate(rows):
  assert r['name']==str(i)
  if 'scores' not in r:
   assert not r['passed']
   continue
  assert r['scale']==scales[i]
  scores=[x/(1 if j==4 else scales[i]) for j,x in enumerate(r['raw'])]
  assert scores==r['scores'] and r['passed']==all(x<=v for x,v in zip(scores,limits[1]))
 for key,c in z['families'].items():
  group,axis=key.split('/')
  j='geometry flux uptake pressure radial hoop'.split().index(axis)
  bound=limits[int(group!='pooled')][j]
  assert c['limit']==bound
  cohort=[r for r in rows if group=='pooled' or r['family']==group]
  assert len(cohort)==(16 if group=='pooled' else 4)
  if all('scores' in r for r in cohort):
   values=[r['scores'][j] for r in cohort]
   value=sum(values)/16 if len(values)==16 else max(values)
   assert math.isclose(value,c['value']) and c['passed']==(value<=bound)
  else:assert c['value'] is None and not c['passed']
 assert float((d/'reward.txt').read_text())==all(x['passed'] for x in z['families'].values())
 print(name,z['counts'])
