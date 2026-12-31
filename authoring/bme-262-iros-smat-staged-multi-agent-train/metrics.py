import json,sys
from pathlib import Path
for c in sys.argv[1:]:
 r=json.loads((Path(__file__).parent/'checks/r1'/c/'results.json').read_text())
 print(c,r['reward'],r['wall_sec'])
 rows=[]
 for case in r['cases']:
  if case['id'].startswith('T') and 'metrics' in case:
   row=list(case['metrics'].values())
   rows.append(row)
   print(case['id'][:3], ' '.join('%.6f'%v for v in row),case['detail'][:40] if 'violation' in case['detail'] else '')
  elif case['id'].startswith('C') and not case['passed']:print(case['detail'])
 for f in (lambda col:sum(col)/len(col),max):
  print(' '.join('%.7f'%f(col) for col in zip(*rows)))
