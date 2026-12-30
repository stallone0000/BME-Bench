import ast,sys,math
from pathlib import Path
for folder in sys.argv[1:]:
 rows=[ast.literal_eval(r[r.index('['):r.index(']')+1]) for r in (Path('revision')/folder/'log').read_text().splitlines() if ' [' in r and r.split()[0]!='pooled']
 if not rows: continue
 print(folder,len(rows))
 for op in (lambda a:math.sqrt(sum(x*x for x in a)/len(a)),max):
  print(' '.join('%.7f'%op(col) for col in zip(*rows)))
