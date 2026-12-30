from pathlib import Path
import json,math,sys,ast
root=Path(__file__).resolve().parent
task=root.parents[2]/'tasks'/root.parent.name
limits=ast.literal_eval((task/'tests/grade.py').read_text().split('LIMIT = ')[1].split('cases =')[0].strip())
rows=[line for line in (task/'environment/CONTRACT.md').read_text().splitlines() if line.startswith('| ')][-7:]
for row in rows:
 name,*vals=row.strip('| ').split(' | ')
 assert limits[0 if name=='Pooled' else int(name)]==list(map(float,vals))
for panel in ('wrapped','fresh'):
 for i in range(12):
  path=root/panel/f'{i}.json'
  if panel=='wrapped':assert path.read_bytes()==(task/'tests'/path.name).read_bytes()
  d=json.loads(path.read_bytes())
  e=json.loads((root/('fresh' if panel=='wrapped' else 'wrapped')/path.name).read_bytes())
  for key in ('fit','replay','cal','target','optical','bank','phase','truth','mid'):assert d[key]!=e[key]
  T=len(d['phase'])
  assert len(d['bank'])==T and T==48+4*(i//4)
  assert all(.02<=f<=.48 for f in d['phase'])
  from itertools import groupby
  assert all(3<=len(list(g))<=8 for _,g in groupby(d['bank']))
  n=int(d['replay'].split()[2])
  for field in ['mid','truth']:
   a=d[field]
   assert len(a)==2+87*n+512*12 and .65<=a[0]<=1<=a[1]<=1.45
  for j,w in enumerate([3]*4+[.62]*2+[.8]*2+[.335]*2):
   assert abs(abs(d['cal'][j]-d['optical'][j])/w-(.065 if j<6 else .024))<1e-12
   assert abs(abs(d['target'][j]-d['optical'][j])/w-(.014 if j<6 else .0035)*(.8+.085*(i%6)))<1e-12
  data=list(map(float,d['fit'].split()))[-84*T:]
  for k in range(T):
   m=data[84*k+12:84*k+84]
   assert m.count(-999)==3*(15+(k+i)%5)
   assert all(x==-999 or -.0025<=x<.0025 for x in m)
  print(panel,i,T,n,d['truth'][:2])
