import sys,json
from pathlib import Path
for name in sys.argv[1:]:
 p=Path('results/r4',name,'results.json')
 if not p.exists():continue
 data=json.loads(p.read_text())
 print(name,data['counts'])
 for k,v in data['families'].items():
    if 'scores' in v:print('%12s'%k,*['%.8g'%x if x else '-' for x in v['scores']])
    else:print(v)
