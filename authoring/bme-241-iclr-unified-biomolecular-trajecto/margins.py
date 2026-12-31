import json,sys
from pathlib import Path
e=Path('evidence/r2')
for arg in sys.argv[1:]:
 p=e/arg/'results.json'
 if not p.exists():continue
 d=json.loads(p.read_text())
 cap=d['ceilings']
 print(arg,d['reward'],d['counts'],d['elapsed_sec'],d['memory'])
 for k,reg in [('pooled',d['pooled']),*d['regimes'].items()]:
    if reg['means']:
        vals=[]
        for key,v in reg['means'].items():
            limit=cap['pooled' if k=='pooled' else 'regime'][key]
            if isinstance(limit,list): limit=limit[int(k[1])]
            vals.append(round(100*(1-v/limit),2))
        print(k[:6],*vals)
