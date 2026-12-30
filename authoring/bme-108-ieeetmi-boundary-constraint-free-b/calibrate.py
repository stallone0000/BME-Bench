import sys,json
from pathlib import Path
p=Path('repair')/sys.argv[1]
for k in ['oracle','strong_competent_baseline','independent','modal']:
 if not (p/k/'results.json').exists():continue
 d=json.loads((p/k/'results.json').read_text())
 if 'pooled' not in d:continue
 print(k,d['pooled'])
 if k=='oracle':
  caps=[]
  for i in range(3):
   g=[list(c['metrics'].values()) for c in d['cases'] if int(c['sigma']>=.5)+int(c['sigma']>=.8)==i]
   caps.append([float('%.2g'%(max(x)*1.24)) for x in zip(*g)])
  caps.append([float('%.2g'%(x*1.24)) for x in d['pooled']['metrics'].values()])
  print(caps)
 for c in d['cases']:
  cap=caps[int(c['sigma']>=.5)+int(c['sigma']>=.8)]
  print(c['id'],*[round(x/y,2) for x,y in zip(c['metrics'].values(),cap)])
