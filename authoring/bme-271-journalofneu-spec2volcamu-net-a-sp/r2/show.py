import sys,json
from pathlib import Path
for label in sys.argv[1:]:
 p=Path(__file__).resolve().parents[1]/'r2-runs'/label/'results.json'
 if p.exists():
  d=json.loads(p.read_text())
  print(label,d['reward'],d['elapsed_sec'],d.get('memory_mib',{}).get('total_mib'))
  for name,r in list(d['metrics']['regimes'].items())+[('all',d['metrics'].get('pooled'))]:
   if r: print(name[:3],*(round(x,5) for x in r.values()))
