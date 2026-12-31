import os,re
from pathlib import Path
t = Path(os.environ['t'])
pool=[.083,.01945,.02245,.183,.0363]
cap=[.093,.027,.02845,.215,.0478]
p=t/'tests/evaluate.py'
s=p.read_text()
for k,v in [('POOL',pool),('CAP',cap)]:
    s=re.sub(k+r' = np.array.*',f'{k} = np.array({v})',s)
p.write_text(s)
p=t/'environment/CONTRACT.md'
table='| Error | Pooled ≤ | Every regime ≤ |\n|---|---:|---:|\n'+'\n'.join(f'| {k} | {u:.5f} | {v:.5f} |' for k,u,v in zip(['Transfer','Early','Late','Order','Withdrawal'],pool,cap))
p.write_text(re.sub(r'LIMITS|\| Error .*?\| Withdrawal [^\n]+',table,p.read_text(),flags=re.S))
