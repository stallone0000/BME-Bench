import json,sys
from pathlib import Path
for p in sorted(Path('r2').glob('*/results.json')):
 d=json.loads(p.read_text())
 rows=d['cases']
 if len(rows)!=48:continue
 checks=rows[17:-1]
 margins=[100*(1-r['value']/r['limit']) for r in checks if r['value']!=None]
 print(p.parent.name, round(d['seconds'],2),d['counts']['pass'],sum('scores' in r for r in rows), [round(x,3) for x in (min(margins),max(margins))] if margins else '-', [sum(not x['pass'] for x in checks[i:i+6]) for i in range(0,30,6)])
 if 'holdout1' in str(p) or 'dev1' in str(p):
  for j in range(0,30,6): print(checks[j]['name'],[round(v,2) for v in margins[j:j+6]])
  for r in rows[1:17]:
   if max(r.get('scores',[10]))>2: print(r)
