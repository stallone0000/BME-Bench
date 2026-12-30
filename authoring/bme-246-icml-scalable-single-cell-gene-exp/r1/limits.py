from compare import read
from pathlib import Path
from statistics import mean
import json
t=Path('../../../tasks')/Path.cwd().parent.name
rows=[]
for i,(a,b) in enumerate(zip(read("cal1"),read("cal2"))):
    denom=.805 if i<6 else .825
    rows.append([round(mean(ab)/denom,4 if j<4 else 1) for j,ab in enumerate(zip(a,b))])
json.dump(rows,open('limits.json','w'))
names=['Index dropout','Rapid reversals','Lot contrast','Partial panel','Short islands','Depth and prevalence skew','Pooled']
table=['| Regime | Lineage | Active | Resting | Ambient | Split | Boundary |','|---|---:|---:|---:|---:|---:|---:|']
for name,row in zip(names,rows):
    table.append('| '+' | '.join([name]+list(map(str,row)))+' |')
print(*table,sep='\n')
f=t/'environment/CONTRACT.md'
s=f.read_text()
start=s.index('TABLE') if 'TABLE' in s else s.index('| Regime |')
f.write_text(s[:start]+'\n'.join(table)+s[s.index('\n\nReward is'):])
f=t/'tests/verifier_workloads.py'
s=f.read_text()
s=s[:min(s.index("POOLED_CEILINGS"),s.find("METRIC_KEYS =") if "METRIC_KEYS =" in s else len(s))] + '''POOLED_CEILINGS = dict(zip(METRIC_KEYS, %s))
REGIME_CEILINGS = [dict(zip(METRIC_KEYS, row)) for row in (
%s
)]

''' % (rows[-1], '\n'.join('    '+str(row)+',' for row in rows[:-1])) + s[s.index('START_SEED ='):]
s=s.replace('POOLED_CEILINGS =','METRIC_KEYS = ("lineage", "active", "resting", "ambient", "split", "boundary")\nPOOLED_CEILINGS =').replace('"recon":','"split":')
f.write_text(s)
