import json,sys
from pathlib import Path
for f in sys.argv[1:]:
 p=Path('runs/repair')/(f+'.json')
 if not p.exists() or not p.stat().st_size: continue
 d=json.loads(p.read_text())
 print(f,d['counts'],d['cases'][-1]['details'])
 a=[]
 for c in d['cases']:
  if c['id'].startswith('regime'):
   if 'metrics' not in c['details']: print(c['details']); continue
   row=list(c['details']['metrics'].values());a.append(row)
   print(c['family'][:3],*(f'{x:.5f}' for x in row),*c['details']['failed_axes'])
 for stat in (max,lambda x: sum(x)/len(x)):
  print('   ',*(f'{stat(col):.5f}' for col in zip(*a)))
