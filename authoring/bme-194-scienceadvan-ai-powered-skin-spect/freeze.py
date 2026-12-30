from pathlib import Path
import json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
metrics=['gain','spectrum','oxygen','exchange','detail','response']
pool=dict(zip(metrics,[.00090,.00367,.01865,.02125,.01755,.01110]))
local=dict(zip(metrics,[.00100,.00565,.02245,.02290,.02420,.01735]))
p=t/'tests/verify.py'
s=p.read_text()
p.write_text(s[:s.index('LIMITS_POOLED =')]+'LIMITS_POOLED = '+json.dumps(pool,indent=4)+'\nLIMITS_REGIME = '+json.dumps(local,indent=4)+'\n\n'+s[s.index('MEM_LIMIT_BYTES ='):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
marker='|---|---:|---:|\n'
p.write_text(s[:s.index(marker)+len(marker)]+''.join(f'| {m.title()} | {pool[m]:.5f} | {local[m]:.5f} |\n' for m in metrics))
